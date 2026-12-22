"""REINFORCE for Space Duel.

    python train.py --minutes 2     # start fresh and write duel.pt
    python train.py --watch         # load duel.pt and play the tracker
"""

import argparse
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from game_engine import SpaceDuel, N_MOVES, Y_RANGE, SHIP_H, BULLET_H
from policy import Policy


# Hyperparameters
GAMES = 16               # complete games per gradient update
GAMMA = 0.9995           # discount per five-tick decision
LR = 1e-3
ENTROPY = 0.01
CHECKPOINT = Path("duel.pt")


# Two fixed opponents for warm-up and evaluation.
def random_bot(obs, can_fire):
    return [(random.randrange(N_MOVES), ready) for ready in can_fire]


def tracker(obs, can_fire):
    actions = []
    for state, ready in zip(obs, can_fire):
        dy = state[3] * Y_RANGE  # positive means the target is below us
        aligned = abs(dy) < (SHIP_H + BULLET_H) / 2
        move = 0 if aligned else (4 if dy > 0 else 3)
        actions.append((move, bool(ready and aligned)))
    return actions


def play(policy, opponent, n=GAMES, watch=False):
    """Run games together so each policy needs just one forward pass per turn."""
    envs = [SpaceDuel() for _ in range(n)] # Run 16 games all together
    obs = [env.observations() for env in envs]  # each new game starts at tick zero
    episodes = [[] for _ in envs]
    results = [None] * n
    active = list(range(n))

    while active:
        # Learner plays Yellow in even games and Red in odd games.
        mine, ready = [], []
        theirs, opp_ready = [], []
        for i in active:
            side = i % 2
            mask = envs[i].can_fire
            mine.append(obs[i][side])
            ready.append(mask[side])
            theirs.append(obs[i][1 - side])
            opp_ready.append(mask[1 - side])

        actions = policy.act(mine, ready)
        replies = opponent(theirs, opp_ready)
        # i is the original game number. j is its row in this turn's smaller batch.
        for j, i in enumerate(active):
            env = envs[i]
            a, b = actions[j], replies[j]
            if i % 2 == 0:
                obs[i], reward, done = env.step(a, b)
            else:
                obs[i], reward, done = env.step(b, a)
                reward = -reward  # engine always reports Yellow's reward
            episodes[i].append((mine[j], a, ready[j], reward))
            if done:
                color = "yellow" if i % 2 == 0 else "red"
                results[i] = "W" if env.winner == color else "L"
                if env.winner == "draw":
                    results[i] = "D"
            if watch and not env.render():
                return [], []
        active = [i for i in active if not envs[i].done]

    if watch:
        envs[0].close()
    return episodes, results


def update(policy, optimizer, episodes):
    # Walk backwards within each game. No reward can spill into another game.
    batch = []
    for episode in episodes:
        G = 0.0
        for state, (move, shot), ready, reward in reversed(episode):
            G = reward + GAMMA * G
            batch.append((state, move, shot, ready, G))

    states, moves, shots, ready, returns = zip(*batch)
    x = torch.from_numpy(np.stack(states))
    G = torch.tensor(returns, dtype=torch.float32)
    G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)

    # Recompute probabilities with gradients, using the same weights that acted.
    move, fire = policy(x)
    # While reloading or cooling down, only movement contributes to the loss.
    mask = torch.tensor(ready, dtype=torch.float32)
    logp = move.log_prob(torch.tensor(moves))
    logp = logp + mask * fire.log_prob(torch.tensor(shots, dtype=torch.float32))
    entropy = move.entropy() + mask * fire.entropy()
    # Positive G reinforces the sampled action. Entropy encourages exploration.
    loss = -(G * logp + ENTROPY * entropy).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return loss.item(), entropy.mean().item()


def evaluate(policy):
    for bot in (random_bot, tracker):
        _, results = play(policy, bot)
        wins, draws, losses = [results.count(k) for k in "WDL"]
        print(f"  {bot.__name__:10s}   W/D/L = {wins}/{draws}/{losses}")


def train(minutes):
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    pool = []
    step = 0
    start = time.monotonic()

    # A two-hour run gives 15 min random, 15 min tracker, 90 min self-play.
    while time.monotonic() - start < 60 * minutes:
        progress = (time.monotonic() - start) / (60 * minutes)
        if progress < 0.125:
            opponent, name = random_bot, "random"
        elif progress < 0.25:
            opponent, name = tracker, "tracker"
        else:
            if not pool or step % 10 == 0:
                frozen = deepcopy(policy).eval().requires_grad_(False)
                pool = (pool + [frozen])[-5:]
            # Pick one opponent for this batch. Only the live policy learns.
            p = random.random()
            if p < 0.1:
                opponent, name = tracker, "tracker"
            elif p < 0.6 or len(pool) == 1:
                opponent, name = pool[-1].act, "latest"
            else:
                opponent, name = random.choice(pool[:-1]).act, "older"

        episodes, results = play(policy, opponent)
        loss, entropy = update(policy, optimizer, episodes)
        step += 1
        if step == 1 or step % 10 == 0:
            print(f"update {step:5d}   vs {name:7s}   wins {results.count('W')}/{GAMES}"
                  f"   loss {loss:.4f}   entropy {entropy:.3f}", flush=True)
            torch.save(policy.state_dict(), CHECKPOINT)
        if step % 50 == 0:
            evaluate(policy)

    torch.save(policy.state_dict(), CHECKPOINT)
    print(f"Saved {CHECKPOINT} after {step} updates ({step * GAMES} training games).")
    evaluate(policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=120, help="training budget (default 120)")
    parser.add_argument("--watch", action="store_true", help="play the saved policy against the tracker")
    args = parser.parse_args()
    torch.set_num_threads(1)  # tiny CPU network
    if args.watch:
        if not CHECKPOINT.exists():
            parser.error("Train first to create duel.pt in this directory.")
        policy = Policy()
        policy.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        _, result = play(policy.eval(), tracker, n=1, watch=True)
        if result:
            print("Learner (Yellow):", result[0])
    elif args.minutes <= 0:
        parser.error("--minutes must be positive")
    else:
        train(args.minutes)
