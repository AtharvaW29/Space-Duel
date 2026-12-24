"""Train the Space Duel experts and aggregate policy.

Run from the repository root:
    python -m agent2.train --run main
    python -m agent2.train --run main --resume
    python -m agent2.train --run main --stage export
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Solver processes import this module on Windows, so PyTorch loads inside main().

JUDGE_FILES = (
    "__init__.py", "inference.py",
    "core/action_mask.py", "core/state_encoder.py",
    "models/aggregate_agent.py", "models/backbone.py", "models/cnn_encoder.py",
    "models/expert_heads.py", "models/gating_network.py", "models/gru_encoder.py",
    "models/mlp_encoder.py", "optimization/primal_dual.py",
)
WEIGHTS_NAME = "duel-agent.pt"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent2.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", "experts", "aggregate", "export"), default="all")
    parser.add_argument("--run", default="main", help="run name under agent2/runs, or a directory path")
    parser.add_argument("--resume", action="store_true", help="continue the run from its last checkpoint")
    parser.add_argument("--expert-games", type=int, help="completed games for each expert (default 512)")
    parser.add_argument("--aggregate-games", type=int, help="completed aggregate games (default 512)")
    parser.add_argument("--seed", type=int, help="training seed (default 42)")
    parser.add_argument("--device", default="auto", help="learner device: auto, cpu or cuda")
    parser.add_argument("--workers", type=int, default=0,
                        help="rollout processes, 0 plays matches in this process")
    parser.add_argument("--solver-workers", type=int, default=0,
                        help="processes for Bellman matrix games, 0 solves them in this process")
    parser.add_argument("--checkpoint-every", type=int, help="completed games between checkpoints")
    parser.add_argument("--experts-from", type=Path,
                        help="expert checkpoint for the aggregate stage (default: this run's)")
    parser.add_argument("--fine-tune", action="store_true",
                        help="also update the backbone and experts in the aggregate stage")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override any TrainConfig field, repeatable")
    parser.add_argument("--bundle", type=Path,
                        help="with --stage export, also copy the judge's files to this new directory")
    args = parser.parse_args(argv)
    for name in ("expert_games", "aggregate_games", "checkpoint_every"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.workers < 0 or args.solver_workers < 0:
        parser.error("worker counts cannot be negative")
    if any("=" not in pair for pair in args.set):
        parser.error("--set expects NAME=VALUE")
    return args


def export_weights(checkpoint: Path, output: Path) -> Path:
    """Write the CPU weights and arena constants that inference.py loads."""
    from .training.checkpoints import load_payload, save_atomic

    state = load_payload(checkpoint)
    return save_atomic({"network": state["network"], "spec": state["spec"],
                        "policy": "aggregate"}, output)


def write_bundle(weights: Path, directory: Path) -> None:
    from .config import PACKAGE_DIR

    if directory.exists() and any(directory.iterdir()):
        raise SystemExit(f"Bundle directory is not empty: {directory}")
    for name in JUDGE_FILES:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE_DIR / name, directory / name)
    shutil.copyfile(weights, directory / WEIGHTS_NAME)


def main(argv=None) -> None:
    args = parse_args(argv)

    import torch

    from .config import PACKAGE_DIR, RUNS_DIR, TrainConfig, expert_scales
    from .models.aggregate_agent import AggregateNetwork
    from .training.aggregate_trainer import AggregateTrainer
    from .training.checkpoints import load_payload
    from .training.expert_trainer import ExpertTrainer

    run_dir = RUNS_DIR / args.run  # An absolute --run path replaces RUNS_DIR.
    experts_path, aggregate_path = run_dir / "experts.pt", run_dir / "aggregate.pt"
    if args.stage == "export":
        if not aggregate_path.is_file():
            raise SystemExit(f"No aggregate checkpoint in {run_dir}")
        weights = export_weights(aggregate_path, PACKAGE_DIR / WEIGHTS_NAME)
        print(f"Wrote {weights}")
        if args.bundle:
            write_bundle(weights, args.bundle)
            print(f"Wrote judge files to {args.bundle}")
        return

    saved = [path for path in (aggregate_path, experts_path) if path.is_file()]
    if args.resume and not saved:
        raise SystemExit(f"Nothing to resume in {run_dir}")
    stage_path = aggregate_path if args.stage == "aggregate" else experts_path
    if not args.resume and (stage_path.is_file() or (args.stage == "all" and saved)):
        raise SystemExit(f"{run_dir} already has checkpoints. Pass --resume or choose another --run.")

    changes = dict(pair.split("=", 1) for pair in args.set)
    changes.update({name: getattr(args, name)
                    for name in ("expert_games", "aggregate_games", "seed", "checkpoint_every")
                    if getattr(args, name) is not None})
    config = TrainConfig()
    if args.resume:
        config = config.override(load_payload(saved[0])["config"])
    config = config.override(changes)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config.seed)
    common = dict(run_dir=run_dir, device=device, workers=args.workers,
                  solver_workers=args.solver_workers)
    print(f"Run {run_dir} | device {device} | {args.workers} rollout and "
          f"{args.solver_workers} solver processes", flush=True)

    def new_network():
        return AggregateNetwork(expert_scales(config))

    try:
        if args.stage in ("all", "experts"):
            trainer = ExpertTrainer(config, new_network(), **common)
            if args.resume and experts_path.is_file():
                trainer.restore()
            print(f"Experts: {trainer.counts} of {config.expert_games} games each", flush=True)
            trainer.run()

        if args.stage in ("all", "aggregate"):
            source = args.experts_from or experts_path
            resuming = args.resume and aggregate_path.is_file()
            if not resuming and not source.is_file():
                raise SystemExit(f"Train the experts first: {source} does not exist")
            network = new_network()
            network.load_state_dict(load_payload(aggregate_path if resuming else source)["network"])
            trainer = AggregateTrainer(config, network, **common, fine_tune=args.fine_tune)
            if resuming:
                trainer.restore()
            else:
                trainer.enlist_experts()
            print(f"Aggregate: {trainer.counts} of {config.aggregate_games} games", flush=True)
            trainer.run()
            print(f"Wrote {export_weights(aggregate_path, run_dir / WEIGHTS_NAME)}")
    except KeyboardInterrupt:
        command = [a for a in (argv if argv is not None else sys.argv[1:]) if a != "--resume"]
        print(f"Resume with: python -m agent2.train {' '.join(command)} --resume", flush=True)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
