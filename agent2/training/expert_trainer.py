"""Shared training loop, and the stage that trains the three experts."""

from __future__ import annotations

import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..config import REWARD_WEIGHTS, TrainConfig
from ..core.env_adapter import engine_spec
from ..models.aggregate_agent import AggregateNetwork
from ..models.expert_heads import EXPERTS
from ..optimization.bellman import GameValueSolver, bellman_targets
from ..optimization.lagrangian import AmmoBudget
from .checkpoints import cpu_state, load_payload, save_atomic
from .opponent_league import TRAINING_STREAM, OpponentLeague
from .replay_buffer import SequenceReplay
from .rollout_worker import MatchTask, RolloutPool, pack_network


class StageTrainer:
    """Collects matches, replays sequences, and checkpoints one stage."""

    stage: str
    stage_id: int  # Separates the random streams of the stages.
    policies: tuple[str, ...]

    def __init__(self, config: TrainConfig, network: AggregateNetwork, run_dir: Path,
                 device: str, workers: int, solver_workers: int):
        self.config, self.run_dir, self.device = config, Path(run_dir), torch.device(device)
        self.workers, self.solver_workers = workers, solver_workers
        self.network = network.to(self.device)
        self.target = deepcopy(self.network).eval().requires_grad_(False)
        self.target.backbone.gru.gru.flatten_parameters()  # Copies lose the packed layout.
        self.optimizer = self.make_optimizer()
        self.replay = SequenceReplay(config.replay_decisions, config.sequence_length,
                                     config.burn_in, config.event_share)
        self.league = OpponentLeague(config.checkpoint_opponent_share,
                                     config.max_checkpoint_opponents)
        self.counts = dict.fromkeys(self.policies, 0)
        self.decisions = self.updates = 0
        self.update_debt = 0.0
        self.rng = np.random.default_rng([TRAINING_STREAM, config.seed, self.stage_id])
        self.recent = deque(maxlen=96)
        self.losses = deque(maxlen=200)
        self.solver = None

    # Stage-specific parts.
    def make_optimizer(self) -> torch.optim.Optimizer:
        raise NotImplementedError

    def loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    def finished_match(self, result) -> None:
        """Hook called once per completed game."""

    def extra_state(self) -> dict:
        return {}

    def restore_extra(self, state: dict) -> None:
        pass

    # Schedule. Everything about game i follows from (seed, stage, i).
    @property
    def games_per_policy(self) -> int:
        raise NotImplementedError

    @property
    def total_games(self) -> int:
        return self.games_per_policy * len(self.policies)

    @property
    def games(self) -> int:
        return sum(self.counts.values())

    def epsilon(self, game: int) -> float:
        c = self.config
        progress = min(1.0, game / max(1.0, c.epsilon_decay_share * self.total_games))
        return c.epsilon_start + progress * (c.epsilon_end - c.epsilon_start)

    def task(self, game: int) -> MatchTask:
        c = self.config
        entropy = (TRAINING_STREAM, c.seed, self.stage_id, game)
        n = len(self.policies)
        return MatchTask(
            policy=self.policies[game % n], seat=game // n % 2,
            opponent=self.league.sample(np.random.default_rng(entropy)), entropy=(*entropy, 1),
            epsilon=self.epsilon(game), opponent_epsilon=c.opponent_epsilon,
            explore_hold=c.explore_hold, record=2 if c.record_both_seats else 1,
        )

    def snapshot(self) -> None:
        """Freeze the current network as a league opponent."""
        number = self.games // self.config.snapshot_every
        policy = self.policies[number % len(self.policies)]
        path = save_atomic({"network": cpu_state(self.network)},
                           self.run_dir / "league" / f"{self.stage}-{self.games:05d}.pt")
        self.league.add_checkpoint(path, policy, f"checkpoint/{self.stage}-{self.games}-{policy}")

    def tensor(self, array) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    def next_values(self, matrices, batch, steps) -> np.ndarray:
        """Masked game values of (N, ..., 18, 18) target matrices after `steps`."""
        rows, times = steps
        matrices = matrices.cpu().numpy()
        heads = matrices.shape[1] if matrices.ndim == 4 else 1
        own = np.repeat(batch.own_masks[rows, times + 1], heads, axis=0)
        other = np.repeat(batch.opponent_masks[rows, times + 1], heads, axis=0)
        return self.solver(matrices.reshape(-1, *matrices.shape[-2:]), own, other).reshape(
            matrices.shape[:-2])

    def update(self) -> None:
        batch = self.replay.sample(self.config.batch_sequences, self.rng)
        loss = self.loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss after {self.updates} updates")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for group in self.optimizer.param_groups for p in group["params"]],
            self.config.grad_clip)
        self.optimizer.step()
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.network.parameters()):
                slow.lerp_(fast, self.config.target_tau)
        self.updates += 1
        self.losses.append(loss.item())

    def absorb(self, result) -> None:
        """Count one completed game and run the updates it pays for."""
        for episode in result.episodes:
            self.replay.add(episode)
        self.counts[result.task.policy] += 1
        self.decisions += result.decisions
        self.recent.append(result)
        self.finished_match(result)
        if self.replay.size >= self.config.warmup_decisions:
            self.update_debt += result.decisions / self.config.decisions_per_update
            while self.update_debt >= 1:
                self.update()
                self.update_debt -= 1

    def run(self) -> None:
        if self.games >= self.total_games:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        c, started, first_game = self.config, perf_counter(), self.games
        self.solver = GameValueSolver(self.solver_workers)
        pool = RolloutPool(self.workers)
        submitted = self.games
        try:
            with open(self.run_dir / f"{self.stage}-games.jsonl", "a", encoding="utf-8") as log:
                while self.games < self.total_games:
                    while submitted < self.total_games and len(pool.pending) < pool.lookahead:
                        pool.submit(pack_network(self.network), self.task(submitted))
                        submitted += 1
                    result = pool.next_result()
                    self.absorb(result)
                    log.write(json.dumps(self.record(result)) + "\n")
                    log.flush()
                    if (self.games % c.snapshot_every == 0
                            and self.games >= c.scripted_share * self.total_games):
                        self.snapshot()
                    if self.games % c.checkpoint_every == 0:
                        self.save()
                    if self.games % 24 == 0 or self.games == self.total_games:
                        self.report(perf_counter() - started, self.games - first_game)
        except KeyboardInterrupt:
            print("\nInterrupted.", flush=True)
            raise
        finally:
            self.save()
            pool.close()
            self.solver.close()

    def record(self, result) -> dict:
        task = result.task
        return {
            "game": self.games, "policy": task.policy, "opponent": task.opponent.label,
            "seat": task.seat, "outcome": result.outcome, "reason": result.reason,
            "decisions": result.decisions, "dealt": result.dealt, "received": result.received,
            "fired": result.fired, "epsilon": round(task.epsilon, 4), "gate": result.gate,
            "updates": self.updates, "fallbacks": result.fallbacks,
            "target_fallbacks": self.solver.fallbacks,
            "loss": float(np.mean(self.losses)) if self.losses else None,
        }

    def report(self, elapsed: float, games: int) -> None:
        outcomes = np.array([r.outcome for r in self.recent])
        loss = f"{np.mean(self.losses):.4f}" if self.losses else "warming up"
        remaining = (self.total_games - self.games) * elapsed / max(1, games)
        print(f"{self.stage} {self.games}/{self.total_games} | updates {self.updates} | loss {loss}"
              f" | last {len(outcomes)}: {(outcomes > 0).sum()}W {(outcomes == 0).sum()}D"
              f" {(outcomes < 0).sum()}L, dealt {np.mean([r.dealt for r in self.recent]):.1f}"
              f" received {np.mean([r.received for r in self.recent]):.1f}"
              f" fired {np.mean([r.fired for r in self.recent]):.0f}"
              f" | {elapsed / 60:.1f} min, about {remaining / 60:.0f} left", flush=True)

    # Checkpoints.
    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / f"{self.stage}.pt"

    def save(self) -> None:
        if self.replay.size:
            self.replay.save(self.run_dir / f"{self.stage}-replay.npz")
        save_atomic({
            "stage": self.stage, "network": cpu_state(self.network),
            "target": cpu_state(self.target), "optimizer": self.optimizer.state_dict(),
            "counts": self.counts, "decisions": self.decisions, "updates": self.updates,
            "update_debt": self.update_debt, "league": self.league.state(),
            "rng": json.dumps(self.rng.bit_generator.state), "extra": self.extra_state(),
            "config": self.config.to_dict(), "spec": engine_spec().to_dict(),
        }, self.checkpoint_path)

    def restore(self) -> None:
        state = load_payload(self.checkpoint_path)
        self.network.load_state_dict(state["network"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.counts = dict(state["counts"])
        self.decisions, self.updates = state["decisions"], state["updates"]
        self.update_debt = state["update_debt"]
        self.league.restore(state["league"])
        self.rng.bit_generator.state = json.loads(state["rng"])
        self.restore_extra(state["extra"])
        replay = self.run_dir / f"{self.stage}-replay.npz"
        if replay.is_file():
            self.replay.load(replay)


class ExpertTrainer(StageTrainer):
    """Alternates the acting expert by game. Every head learns from every game,
    because each transition stores the components of all three objectives."""

    stage, stage_id, policies = "experts", 1, EXPERTS

    def __init__(self, config, *args, **kwargs):
        self.budget = AmmoBudget(config.ammo_budget, config.lagrangian_lr,
                                 config.lagrangian_max, config.lagrangian)
        super().__init__(config, *args, **kwargs)

    @property
    def games_per_policy(self):
        return self.config.expert_games

    def make_optimizer(self):
        learned = [*self.network.backbone.parameters(), *self.network.experts.parameters()]
        return torch.optim.Adam(learned, lr=self.config.learning_rate)

    def reward_matrix(self) -> np.ndarray:
        """(component, expert) weights, scaled, with the current ammo multiplier."""
        weights = np.stack([REWARD_WEIGHTS[name].signed() for name in EXPERTS], axis=1)
        weights[3, EXPERTS.index("strategy")] -= self.budget.multiplier
        return self.config.value_scale * weights

    def loss(self, batch):
        numerical, grids = self.tensor(batch.numerical), self.tensor(batch.grids)
        with torch.no_grad():
            future = self.target(numerical, grids).payoffs
        trained = np.nonzero(batch.train)
        terminal = batch.terminal[trained]
        live = tuple(axis[~terminal] for axis in trained)
        values = np.zeros((len(terminal), len(EXPERTS)))
        values[~terminal] = self.next_values(future[live[0], live[1] + 1], batch, live)
        rewards = batch.components[trained] @ self.reward_matrix()
        targets = bellman_targets(rewards, terminal[:, None], values, self.config.expert_gamma)

        payoffs = self.network(numerical[:, :-1], grids[:, :-1]).payoffs
        own, other = batch.actions[trained].T
        predicted = payoffs[trained[0], trained[1], :, own, other]
        return F.huber_loss(predicted, self.tensor(targets.astype(np.float32)))

    def finished_match(self, result):
        if result.task.policy == "strategy":
            self.budget.update(result.fired / engine_spec().total_ammo)

    def extra_state(self):
        return {"ammo_multiplier": self.budget.multiplier}

    def restore_extra(self, state):
        self.budget.multiplier = state["ammo_multiplier"]
