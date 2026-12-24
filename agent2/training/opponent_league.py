"""Opponent specs, the training and held-out pools, and frozen checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.state_encoder import GameSpec
from ..opponents.defensive_agent import DefensiveEvader
from ..opponents.mechanics_agent import MechanicsPilot
from ..opponents.predictive_agent import PredictiveTracker
from ..opponents.random_agent import RandomPilot
from ..opponents.tracker_agent import TargetTracker

SCRIPTED = {pilot.name: pilot for pilot in (
    RandomPilot, TargetTracker, PredictiveTracker, DefensiveEvader, MechanicsPilot)}
CHECKPOINT = "checkpoint"

# First entropy word for every seed, so training and evaluation never share a stream.
TRAINING_STREAM, HELD_OUT_STREAM = 1, 2


@dataclass(frozen=True)
class OpponentSpec:
    """Everything needed to rebuild one frozen opponent in any process."""

    label: str
    family: str
    params: dict = field(default_factory=dict, hash=False)

    def build(self, spec: GameSpec, seed: int):
        if self.family == CHECKPOINT:
            from ..models.aggregate_agent import AggregateAgent
            from .checkpoints import load_network

            return AggregateAgent(load_network(self.params["path"]), spec,
                                  policy=self.params["policy"], seed=seed)
        return SCRIPTED[self.family](spec, seed=seed, **self.params)


def _pool(*entries) -> tuple[OpponentSpec, ...]:
    return tuple(OpponentSpec(f"{family}/{variant}", family, params)
                 for family, variant, params in entries)


TRAINING_POOL = _pool(
    ("random", "jitter", dict(fire_rate=0.5)),
    ("random", "sweeper", dict(fire_rate=1.0, max_hold=8)),
    ("random", "charger", dict(fire_rate=0.8, max_hold=5, forward_bias=1.0)),
    ("tracker", "mid", dict(advance=0.5)),
    ("tracker", "close", dict(advance=0.95, tolerance=0.8)),
    ("tracker", "far", dict(advance=0.1, lapse=0.2)),
    ("tracker", "dodging", dict(advance=0.6, dodge=True, focus=0.7)),
    ("predictive", "full", dict(lead=1.0, advance=0.4)),
    ("predictive", "half", dict(lead=0.5, advance=0.7, dodge=True, focus=0.8)),
    ("predictive", "smooth", dict(lead=0.9, smoothing=0.2, advance=0.2)),
    ("defensive", "deep", dict(depth=0.05, fire_rate=0.2, focus=0.8)),
    ("defensive", "counter", dict(depth=0.35, fire_rate=0.8, drift_every=8, focus=0.6)),
    ("mechanics", "bait", dict(mode="bait", focus=0.75)),
    ("mechanics", "edge", dict(mode="edge", focus=0.6)),
    ("mechanics", "divider", dict(mode="divider", focus=0.8)),
    ("mechanics", "lead", dict(mode="lead")),
)

# Different parameters for every family. Never sampled in training.
HELD_OUT_POOL = _pool(
    ("random", "held-drifter", dict(fire_rate=0.7, max_hold=12, forward_bias=0.5)),
    ("tracker", "held-near", dict(advance=0.8, tolerance=0.6, lapse=0.1)),
    ("tracker", "held-dodger", dict(advance=0.3, dodge=True, focus=0.85)),
    ("predictive", "held-lead", dict(lead=0.75, smoothing=0.35, advance=0.55, dodge=True, focus=0.65)),
    ("defensive", "held-evader", dict(depth=0.2, fire_rate=0.5, drift_every=20, focus=0.9)),
    ("mechanics", "held-bait", dict(mode="bait", patience=14, tolerance=0.8, focus=0.7)),
    ("mechanics", "held-edge", dict(mode="edge", patience=55, focus=0.8)),
    ("mechanics", "held-lead", dict(mode="lead", late_s=35.0)),
)


class OpponentLeague:
    """Samples one frozen opponent per episode."""

    def __init__(self, checkpoint_share: float, max_checkpoints: int):
        self.checkpoint_share, self.max_checkpoints = checkpoint_share, max_checkpoints
        self.checkpoints: list[OpponentSpec] = []

    def add_checkpoint(self, path, policy: str, label: str) -> None:
        """Append a snapshot, keeping the oldest one and the most recent ones."""
        self.checkpoints.append(
            OpponentSpec(label, CHECKPOINT, {"path": str(path), "policy": policy}))
        if len(self.checkpoints) > self.max_checkpoints:
            del self.checkpoints[1]

    def sample(self, rng: np.random.Generator) -> OpponentSpec:
        if self.checkpoints and rng.random() < self.checkpoint_share:
            return self.checkpoints[rng.integers(len(self.checkpoints))]
        return TRAINING_POOL[rng.integers(len(TRAINING_POOL))]

    def state(self) -> list:
        return [[c.label, c.params["path"], c.params["policy"]] for c in self.checkpoints]

    def restore(self, state) -> None:
        self.checkpoints = [OpponentSpec(label, CHECKPOINT, {"path": path, "policy": policy})
                            for label, path, policy in state]
