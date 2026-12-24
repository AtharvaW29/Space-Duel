"""Compare the experts, the equal blend and the learned aggregate.

Every policy plays the same opponents, seeds and seats. Run from the
repository root:
    python -m agent2.evaluate --weights agent2/runs/main/aggregate.pt --workers 8
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent2.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, help="any checkpoint (default agent2/duel-agent.pt)")
    parser.add_argument("--policies", nargs="+", metavar="NAME",
                        help="defense, offense, strategy, equal, aggregate (default all)")
    parser.add_argument("--opponents", choices=("held-out", "training"), default="held-out")
    parser.add_argument("--seeds", type=int, default=8, help="seeds per opponent and seat")
    parser.add_argument("--seed", type=int, default=0, help="base evaluation seed")
    parser.add_argument("--workers", type=int, default=0, help="match processes, 0 runs in this one")
    parser.add_argument("--latency-decisions", type=int, default=2000,
                        help="timed act() calls per thread setting, 0 skips the measurement")
    parser.add_argument("--output", type=Path, help="write all results as JSON")
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.workers < 0 or args.latency_decisions < 0:
        parser.error("--seeds must be positive and other counts cannot be negative")
    return args


def summarize(results) -> dict:
    outcomes = np.array([r.outcome for r in results])
    dealt, received, fired = (np.array([getattr(r, name) for r in results], float)
                              for name in ("dealt", "received", "fired"))
    gates = [r.gate for r in results if r.gate]
    return {
        "games": len(results), "wins": int((outcomes > 0).sum()),
        "draws": int((outcomes == 0).sum()), "losses": int((outcomes < 0).sum()),
        "score": float(outcomes.mean()),
        "dealt": float(dealt.mean()), "received": float(received.mean()),
        "fired": float(fired.mean()),
        "damage_per_round": float(dealt.sum() / max(1.0, fired.sum())),
        "timeout_rate": float(np.mean([r.reason == "timeout" for r in results])),
        "decisions": float(np.mean([r.decisions for r in results])),
        "gate": np.mean(gates, axis=0).tolist() if gates else None,
        "fallbacks": sum(r.fallbacks for r in results),
        "max_gap": max(r.max_gap for r in results),
    }


def play_all(weights: Path, policies, pool, args) -> dict:
    from .training.checkpoints import load_network
    from .training.opponent_league import HELD_OUT_STREAM
    from .training.rollout_worker import MatchTask, RolloutPool, pack_network

    packed = pack_network(load_network(str(weights)))
    tasks = [
        MatchTask(policy, opponent, seat, (HELD_OUT_STREAM, args.seed, index, seed, seat))
        for policy in policies for index, opponent in enumerate(pool)
        for seed in range(args.seeds) for seat in (0, 1)
    ]
    matches = RolloutPool(args.workers)
    results = defaultdict(list)
    try:
        for task in tasks:
            matches.submit(packed, task, True)
        for number, task in enumerate(tasks, 1):
            results[task.policy].append(matches.next_result())
            if number % (len(tasks) // len(policies)) == 0:
                print(f"Played {number}/{len(tasks)} matches", flush=True)
    finally:
        matches.close()
    return results


def measure_latency(weights: Path, pool, decisions: int, threads: int, warmup: int = 100) -> dict:
    """Time act() on the judge's load path over real held-out matches."""
    import torch

    from .core.env_adapter import engine_spec, make_env
    from .inference import load_agent
    from .training.opponent_league import HELD_OUT_STREAM

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        agent, env, times, match = load_agent(weights, seed=0), make_env(), [], 0
        while len(times) < warmup + decisions:
            opponent = pool[match % len(pool)].build(engine_spec(), [HELD_OUT_STREAM, match])
            seat = match % 2
            match += 1
            observations = env.reset()
            agent.reset()
            while not env.done and len(times) < warmup + decisions:
                started = perf_counter()
                action = agent.act(observations[seat])
                times.append(1000 * (perf_counter() - started))
                actions = (action, opponent.act(observations[1 - seat]))
                observations, _, _ = env.step(*(actions if seat == 0 else actions[::-1]))
    finally:
        torch.set_num_threads(previous)
    p50, p95, p99 = np.percentile(times[warmup:], (50, 95, 99))
    return {"threads": threads, "decisions": decisions, "p50_ms": p50, "p95_ms": p95,
            "p99_ms": p99, "max_ms": max(times[warmup:])}


def main(argv=None) -> None:
    args = parse_args(argv)

    import torch

    from .config import PACKAGE_DIR
    from .models.aggregate_agent import POLICIES
    from .models.expert_heads import EXPERTS
    from .training.opponent_league import HELD_OUT_POOL, TRAINING_POOL

    weights = args.weights or PACKAGE_DIR / "duel-agent.pt"
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}")
    policies = tuple(args.policies or POLICIES)
    unknown = set(policies) - set(POLICIES)
    if unknown:
        raise SystemExit(f"Unknown policies: {', '.join(sorted(unknown))}")
    pool = HELD_OUT_POOL if args.opponents == "held-out" else TRAINING_POOL

    if not args.workers:
        torch.set_num_threads(1)  # The network is too small to gain from more.
    results = play_all(weights, policies, pool, args)
    report = {"weights": str(weights), "opponents": args.opponents, "seeds": args.seeds,
              "seed": args.seed, "policies": {}, "versus_aggregate": {}}

    print(f"\n{'policy':<11}{'W/D/L':>13}{'score':>8}{'dealt':>7}{'recvd':>7}{'fired':>7}"
          f"{'dmg/rnd':>9}{'timeout':>9}{'fallback':>9}{'max gap':>9}")
    for policy in policies:
        s = summarize(results[policy])
        print(f"{policy:<11}{s['wins']:>5}/{s['draws']}/{s['losses']:<4}{s['score']:>+8.3f}"
              f"{s['dealt']:>7.2f}{s['received']:>7.2f}{s['fired']:>7.1f}"
              f"{s['damage_per_round']:>9.3f}{s['timeout_rate']:>9.2f}{s['fallbacks']:>9}"
              f"{s['max_gap']:>9.1e}")
        report["policies"][policy] = {"overall": s, "by_opponent": {
            opponent.label: summarize([r for r in results[policy]
                                       if r.task.opponent.label == opponent.label])
            for opponent in pool}}

    print(f"\nW/D/L by opponent\n{'':<26}" + "".join(f"{p:>12}" for p in policies))
    for opponent in pool:
        cells = (report["policies"][p]["by_opponent"][opponent.label] for p in policies)
        print(f"{opponent.label:<26}" + "".join(
            f"{c['wins']:>6}/{c['draws']}/{c['losses']}".rjust(12) for c in cells))

    if "aggregate" in policies:
        gate = report["policies"]["aggregate"]["overall"]["gate"]
        print("\nMean gate weights: " + ", ".join(f"{n} {w:.3f}" for n, w in zip(EXPERTS, gate)))
        base = np.array([r.outcome for r in results["aggregate"]])
        for policy in policies:
            if policy == "aggregate":
                continue
            # Matches are paired by opponent, seed and seat.
            difference = base - np.array([r.outcome for r in results[policy]])
            error = 1.96 * difference.std(ddof=1) / np.sqrt(len(difference))
            report["versus_aggregate"][policy] = {
                "mean": float(difference.mean()), "ci95": float(error)}
            print(f"aggregate minus {policy}: {difference.mean():+.3f} +/- {error:.3f}")

    if args.latency_decisions:
        report["latency"] = []
        for threads in sorted({1, torch.get_num_threads()}):
            timing = measure_latency(weights, pool, args.latency_decisions, threads)
            report["latency"].append(timing)
            print(f"act() on CPU, caller at {threads} thread(s): p50 {timing['p50_ms']:.2f} ms, "
                  f"p95 {timing['p95_ms']:.2f} ms, p99 {timing['p99_ms']:.2f} ms "
                  f"(target 10 ms p99)")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
