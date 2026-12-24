"""Headless matches between a network policy and one league opponent."""

from __future__ import annotations

import io
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import torch

from ..core.action_mask import canonical_action, decode_action, legal_mask
from ..core.env_adapter import engine_spec, make_env
from ..core.rewards import match_result, reward_components, ship_status
from ..core.state_encoder import StateEncoder
from ..models.aggregate_agent import AggregateAgent, AggregateNetwork
from ..optimization.bellman import ignore_interrupts
from .opponent_league import OpponentSpec
from .replay_buffer import Episode


@dataclass(frozen=True)
class MatchTask:
    policy: str
    opponent: OpponentSpec
    seat: int                      # 0 plays Yellow, 1 plays Red.
    entropy: tuple[int, ...]       # Seeds every random choice in the match.
    epsilon: float = 0.0
    opponent_epsilon: float = 0.0
    explore_hold: int = 1
    record: int = 0                # Seats to store: 0 none, 1 learner, 2 both.


@dataclass
class MatchResult:
    task: MatchTask
    outcome: float     # +1, 0 or -1 for the learner.
    reason: str
    decisions: int
    dealt: int
    received: int
    fired: int
    fallbacks: int
    gate: list | None  # Mean gate weights, for blended policies.
    max_gap: float     # Largest duality gap seen, with diagnostics on.
    episodes: list


class Explorer:
    """Replaces some decisions with legal random actions held for a few steps."""

    def __init__(self, epsilon: float, hold: int, rng: np.random.Generator):
        self.hold, self.rng = hold, rng
        # Start less often when actions persist, so epsilon is the share explored.
        mean = (1 + hold) / 2
        self.start = epsilon / (epsilon + mean * (1 - epsilon)) if epsilon < 1 else 1.0
        self.left, self.action = 0, 0

    def __call__(self, action: int, can_fire: bool) -> int:
        if self.left == 0 and self.rng.random() < self.start:
            self.left = int(self.rng.integers(1, self.hold + 1))
            self.action = int(self.rng.choice(np.flatnonzero(legal_mask(can_fire))))
        if self.left:
            self.left -= 1
            return canonical_action(*decode_action(self.action), can_fire)
        return action


def play_match(network: AggregateNetwork, task: MatchTask, diagnostics: bool = False) -> MatchResult:
    spec, env = engine_spec(), make_env()
    seeds = np.random.SeedSequence(task.entropy).generate_state(4)
    learner = AggregateAgent(network, spec, task.policy, seed=int(seeds[0]), diagnostics=diagnostics)
    pilots = [learner, task.opponent.build(spec, int(seeds[1]))]
    explorers = [Explorer(task.epsilon, task.explore_hold, np.random.default_rng(seeds[2])),
                 Explorer(task.opponent_epsilon, task.explore_hold, np.random.default_rng(seeds[3]))]
    seats = (task.seat, 1 - task.seat)  # Seat of the learner, then the opponent.
    encoders = [None, StateEncoder(spec)]
    recorded = range(task.record)
    inputs, flags, actions, components = ([[] for _ in range(2)] for _ in range(4))
    gate_sum, max_gap = None, 0.0

    observations = env.reset()
    for pilot in pilots:
        pilot.reset()

    def store_observation(who):
        obs = observations[seats[who]]
        inputs[who].append(encoders[who].encode(obs) if encoders[who] else learner.last_inputs)
        flags[who].append((obs["agent"]["can_fire"], obs["opponent"]["can_fire"]))

    while not env.done:
        chosen = []
        for who, pilot in enumerate(pilots):
            obs = observations[seats[who]]
            can_fire = obs["agent"]["can_fire"]
            chosen.append(explorers[who](canonical_action(*pilot.act(obs), can_fire), can_fire))
        for who in recorded:
            store_observation(who)
        if learner.last_gate is not None:
            gate_sum = learner.last_gate + (0 if gate_sum is None else gate_sum)
        max_gap = max(max_gap, learner.last_solution.gap or 0.0)

        before = ship_status(env)
        by_seat = chosen if task.seat == 0 else chosen[::-1]
        observations, _, _ = env.step(*map(decode_action, by_seat))
        after = ship_status(env)
        for who in recorded:
            actions[who].append((chosen[who], chosen[1 - who]))
            components[who].append(reward_components(before, after, env.winner, seats[who], spec))

    # The final observation completes the last window but is never bootstrapped.
    for who in recorded:
        if who == 0:
            obs = observations[seats[0]]
            inputs[0].append(learner.encoder.encode(obs))
            flags[0].append((obs["agent"]["can_fire"], obs["opponent"]["can_fire"]))
        else:
            store_observation(who)

    status = ship_status(env)
    decisions = -(-env.tick // spec.repeat)
    return MatchResult(
        task=task, outcome=match_result(env.winner, task.seat), reason=env.reason,
        decisions=decisions,
        dealt=spec.hp - status[seats[1]][0], received=spec.hp - status[seats[0]][0],
        fired=spec.total_ammo - status[seats[0]][1], fallbacks=learner.fallbacks,
        gate=None if gate_sum is None else (gate_sum / decisions).tolist(), max_gap=max_gap,
        episodes=[Episode.from_lists(inputs[w], flags[w], actions[w], components[w])
                  for w in recorded],
    )


def pack_network(network: AggregateNetwork) -> bytes:
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in network.state_dict().items()}, buffer)
    return buffer.getvalue()


@lru_cache(maxsize=2)
def _unpack_network(weights: bytes) -> AggregateNetwork:
    network = AggregateNetwork()
    network.load_state_dict(torch.load(io.BytesIO(weights), weights_only=True))
    return network.eval().requires_grad_(False)


def _init_worker() -> None:
    ignore_interrupts()
    torch.set_num_threads(1)


def _run_task(weights: bytes, task: MatchTask, diagnostics: bool) -> MatchResult:
    return play_match(_unpack_network(weights), task, diagnostics)


class RolloutPool:
    """Runs matches here (workers=0) or in spawned processes.

    Results always come back in submission order, so a parallel run is repeatable
    for a given worker count.
    """

    def __init__(self, workers: int = 0):
        self.workers = workers
        self.pending = deque()
        self._pool = ProcessPoolExecutor(
            workers, get_context("spawn"), initializer=_init_worker) if workers else None

    @property
    def lookahead(self) -> int:
        """Matches kept in flight."""
        return self.workers + 2 if self.workers else 1

    def submit(self, weights: bytes, task: MatchTask, diagnostics: bool = False) -> None:
        job = (weights, task, diagnostics)
        self.pending.append(self._pool.submit(_run_task, *job) if self._pool else job)

    def next_result(self) -> MatchResult:
        job = self.pending.popleft()
        return job.result() if self._pool else _run_task(*job)

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(cancel_futures=True)
