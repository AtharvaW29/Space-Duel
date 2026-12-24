"""Train the recurrent minimax agent or run headless matches from the game root."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .agent import DuelAgent, DuelNetwork
from .solver import solve_minimax
from .utils import (
    AgentDuel,
    RandomAgent,
    decode_action,
    encode_observation,
    history_window,
    legal_actions,
)

# Configuration
SEED = 42
DEVICE = "cuda"
TORCH_THREADS = 4
HISTORY_STEPS = 50
CHECKPOINT = Path(__file__).resolve().with_name("duel_agent.pt")
EVALUATION_ROUNDS = 2

TRAINING_ROUNDS = 36
GAMMA = 0.997
LEARNING_RATE = 3e-4
REPLAY_CAPACITY = 2048
BATCH_SIZE = 4
UPDATE_INTERVAL = 64  # Run a sampled replay update every N collected decisions.
TARGET_SYNC_INTERVAL = 30  # Optimizer updates between target-network copies.
SELF_PLAY_PROBABILITY = 0.5  # Otherwise collect against the random opponent.
EXPLORATION_PROBABILITY = 0.10

COLORS = ("yellow", "red")


@dataclass
class ReplayState:
    env: AgentDuel
    side: int
    history: tuple[np.ndarray, ...]


def network_inputs(encoded, histories, history_steps, device):
    numerical, spatial = zip(*encoded)
    windows, lengths = zip(*(history_window(history, history_steps) for history in histories))
    return (
        torch.as_tensor(np.stack(numerical), device=device),
        torch.as_tensor(np.stack(spatial), device=device),
        torch.as_tensor(np.stack(windows)[:, :max(lengths)], device=device),
        torch.tensor(lengths, device=device),
    )


@torch.no_grad()
def bellman_backup(sample, observation, target, history_steps, device):
    """Roll out legal joint actions and bootstrap nonterminal successors."""
    own_ids = legal_actions(observation["agent"]["can_fire"])
    opponent_ids = legal_actions(observation["opponent"]["can_fire"])
    matrix_index = np.ix_(own_ids, opponent_ids)
    payoff = np.empty((len(own_ids), len(opponent_ids)), dtype=np.float32)
    next_states = []
    next_indices = []

    for row, own_id in enumerate(own_ids):
        for column, opponent_id in enumerate(opponent_ids):
            actions = (decode_action(own_id), decode_action(opponent_id))
            if sample.side == 1:
                actions = actions[::-1]
            observations, yellow_reward, done = sample.env.fork().step(*actions)
            payoff[row, column] = yellow_reward if sample.side == 0 else -yellow_reward
            if not done:
                next_states.append(encode_observation(observations[sample.side]))
                next_indices.append((row, column))

    if next_states:
        prefix = sample.history[-(history_steps - 1):] if history_steps > 1 else ()
        next_histories = [(*prefix, numerical) for numerical, _ in next_states]
        _, continuation = target(*network_inputs(next_states, next_histories, history_steps, device))
        rows, columns = zip(*next_indices)
        payoff[rows, columns] += GAMMA * continuation.cpu().numpy()

    _, value = solve_minimax(payoff)
    return matrix_index, payoff, value


def update_model(samples, model, target, optimizer, history_steps, device):
    observations = [sample.env.observations()[sample.side] for sample in samples]
    encoded = [encode_observation(observation) for observation in observations]
    histories = [sample.history for sample in samples]
    backups = [
        bellman_backup(sample, observation, target, history_steps, device)
        for sample, observation in zip(samples, observations)
    ]

    model.train()
    q, value = model(*network_inputs(encoded, histories, history_steps, device))
    q_losses = []
    for predicted, (indices, payoff, _) in zip(q, backups):
        rows, columns = (torch.as_tensor(index, device=device) for index in indices)
        target_payoff = torch.as_tensor(payoff, device=device)
        q_losses.append(F.smooth_l1_loss(predicted[rows, columns], target_payoff))
    target_values = torch.tensor([backup[2] for backup in backups], device=device, dtype=value.dtype)
    loss = torch.stack(q_losses).mean() + F.smooth_l1_loss(value, target_values)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    model.eval()
    return loss.item()


def train(rounds):
    rng = Random(SEED)
    env = AgentDuel()
    model = DuelNetwork().to(DEVICE)
    learner = DuelAgent(model, history_steps=HISTORY_STEPS, seed=SEED, device=DEVICE)
    target = deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    replay = deque(maxlen=REPLAY_CAPACITY)
    random_policy = RandomAgent(seed=SEED)
    decisions = updates = 0
    last_loss = None

    for episode in range(rounds):
        side = episode % 2
        opponent = random_policy
        if rng.random() < SELF_PLAY_PROBABILITY:
            opponent = DuelAgent(
                deepcopy(model), history_steps=HISTORY_STEPS, seed=episode, device=DEVICE
            )
        observations = env.reset()
        learner.reset()
        history = deque(maxlen=HISTORY_STEPS)
        while not env.done:
            observation = observations[side]
            numerical, _ = encode_observation(observation)
            history.append(numerical)
            replay.append(ReplayState(env.fork(), side, tuple(history)))

            own_action = learner.act(observation)
            if rng.random() < EXPLORATION_PROBABILITY:
                own_action = random_policy.act(observation)
            other_action = opponent.act(observations[1 - side])
            actions = (own_action, other_action)
            if side == 1:
                actions = actions[::-1]
            observations, _, _ = env.step(*actions)
            decisions += 1

            if len(replay) >= BATCH_SIZE and decisions % UPDATE_INTERVAL == 0:
                samples = rng.sample(list(replay), BATCH_SIZE)
                last_loss = update_model(samples, model, target, optimizer, HISTORY_STEPS, DEVICE)
                updates += 1
                if updates % TARGET_SYNC_INTERVAL == 0:
                    target.load_state_dict(model.state_dict())

        loss = "pending" if last_loss is None else f"{last_loss:.4f}"
        print(f"Train {episode + 1}/{rounds} | updates {updates} | loss {loss} | {env.winner}",
              flush=True)

    if not updates:
        raise RuntimeError("Training collected too few decisions for an update")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".tmp")
    torch.save({"model_state_dict": model.state_dict(), "history_steps": HISTORY_STEPS}, temporary)
    temporary.replace(CHECKPOINT)
    print(f"Saved {CHECKPOINT}")


def evaluate(agent, rounds):
    env = AgentDuel()
    opponent = RandomAgent(seed=SEED + 1)
    outcomes = Counter()
    for episode in range(rounds):
        side = episode % 2
        agent.reset()
        policies = (agent, opponent) if side == 0 else (opponent, agent)
        observations = env.reset()
        latencies = []
        while not env.done:
            start = perf_counter()
            own_action = agent.act(observations[side])
            latencies.append(1000.0 * (perf_counter() - start))
            other_action = policies[1 - side].act(observations[1 - side])
            actions = (own_action, other_action)
            if side == 1:
                actions = actions[::-1]
            observations, _, _ = env.step(*actions)

        outcome = "draw" if env.winner == "draw" else "win" if env.winner == COLORS[side] else "loss"
        outcomes[outcome] += 1
        print(f"Round {episode + 1} as {COLORS[side]} | {outcome} ({env.reason})"
              f" | p95 decision {np.percentile(latencies, 95):.2f} ms")
    print(f"Total | {outcomes['win']} wins | {outcomes['draw']} draws | {outcomes['loss']} losses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train and save a checkpoint")
    parser.add_argument("--rounds", type=int, help="Override the round count for the selected mode")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be at least 1")

    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    if args.train:
        train(args.rounds or TRAINING_ROUNDS)
        return

    if CHECKPOINT.is_file():
        agent = DuelAgent.from_checkpoint(CHECKPOINT, device=DEVICE, seed=SEED)
        print(f"Loaded {CHECKPOINT}")
    else:
        agent = DuelAgent(DuelNetwork(), history_steps=HISTORY_STEPS, seed=SEED, device=DEVICE)
        print("Evaluating untrained weights for a smoke run. Use --train to create a checkpoint.")
    evaluate(agent, args.rounds or EVALUATION_ROUNDS)


if __name__ == "__main__":
    main()
