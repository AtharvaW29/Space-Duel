"""All training and evaluation settings in one place."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .core.rewards import RewardWeights
from .models.expert_heads import EXPERTS

PACKAGE_DIR = Path(__file__).resolve().parent
RUNS_DIR = PACKAGE_DIR / "runs"

# A match can move at most one full HP bar each way, so with terminal = 1 even a
# costly win stays ahead of a loss for every expert. The ammo weight is kept low
# enough that a shot pays off at a hit chance of about 4%, or strategy stops firing.
REWARD_WEIGHTS = {
    "defense": RewardWeights(terminal=1.0, dealt=0.3, received=1.0),
    "offense": RewardWeights(terminal=1.0, dealt=1.0, received=0.3),
    "strategy": RewardWeights(terminal=1.0, dealt=0.6, received=0.6, ammo=0.2),
}
AGGREGATE_REWARD = RewardWeights(terminal=1.0)
assert tuple(REWARD_WEIGHTS) == EXPERTS


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42

    # Completed engine games. The expert count applies to each expert.
    expert_games: int = 512
    aggregate_games: int = 512

    # Targets. Shaped rewards arrive within seconds, match results do not.
    expert_gamma: float = 0.99
    aggregate_gamma: float = 0.997
    target_tau: float = 0.005
    # Expert payoffs are learned at this multiple of the reward. One hit is worth
    # about 0.1, which is small enough for optimizer noise to hide action gaps.
    value_scale: float = 10.0

    # Replay windows, in decisions.
    sequence_length: int = 25
    burn_in: int = 10
    batch_sequences: int = 24
    replay_decisions: int = 400_000
    warmup_decisions: int = 10_000
    event_share: float = 0.25  # Windows centred on damage or a match end.
    record_both_seats: bool = True

    # Optimization.
    learning_rate: float = 3e-4
    gate_learning_rate: float = 1e-3
    fine_tune_learning_rate: float = 3e-5
    grad_clip: float = 10.0
    decisions_per_update: int = 48  # Learner-seat decisions collected per update.

    # Exploration over legal actions. Random actions persist for a few decisions.
    epsilon_start: float = 0.5
    epsilon_end: float = 0.05
    epsilon_decay_share: float = 0.6  # Share of the stage spent decaying.
    opponent_epsilon: float = 0.05
    explore_hold: int = 5

    # League. Snapshots start after the scripted-only phase of each stage.
    scripted_share: float = 0.25
    snapshot_every: int = 96
    checkpoint_opponent_share: float = 0.3
    max_checkpoint_opponents: int = 12

    # Optional ammo budget for the strategy expert. Off by default.
    lagrangian: bool = False
    ammo_budget: float = 0.6
    lagrangian_lr: float = 0.02
    lagrangian_max: float = 1.0

    checkpoint_every: int = 96  # Completed games.

    def to_dict(self) -> dict:
        return asdict(self)

    def override(self, pairs: dict) -> "TrainConfig":
        """Apply name -> value updates, casting strings to each field's type."""
        types = {f.name: type(getattr(self, f.name)) for f in fields(self)}
        changes = {}
        for name, value in pairs.items():
            if name not in types:
                raise ValueError(f"Unknown setting {name!r}")
            if types[name] is bool and isinstance(value, str):
                if value.lower() not in ("true", "false"):
                    raise ValueError(f"{name} must be true or false")
                value = value.lower() == "true"
            changes[name] = types[name](value)
        return replace(self, **changes)


def expert_scales(config: TrainConfig) -> tuple[float, ...]:
    """Fixed divisors that put every expert's payoffs on a common range."""
    scales = {name: weights.scale for name, weights in REWARD_WEIGHTS.items()}
    if config.lagrangian:
        scales["strategy"] += config.lagrangian_max
    return tuple(config.value_scale * scales[name] for name in EXPERTS)
