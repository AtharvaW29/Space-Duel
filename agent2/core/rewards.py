"""Per-decision reward components and the expert objectives built from them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env_adapter import SEATS
from .state_encoder import GameSpec

COMPONENTS = ("terminal", "dealt", "received", "ammo")


@dataclass(frozen=True)
class RewardWeights:
    """Reward = terminal*result + dealt*hp_dealt - received*hp_lost - ammo*rounds_fired.

    HP and rounds are fractions of the starting budgets, so each weight is the
    most that component can contribute over a whole match.
    """

    terminal: float = 1.0
    dealt: float = 0.0
    received: float = 0.0
    ammo: float = 0.0

    def signed(self) -> np.ndarray:
        return np.array((self.terminal, self.dealt, -self.received, -self.ammo), dtype=np.float32)

    @property
    def scale(self) -> float:
        """Largest absolute return, used to put expert values on one scale."""
        return self.terminal + max(self.dealt, self.received + self.ammo)


def ship_status(env) -> tuple[tuple[int, int], tuple[int, int]]:
    """(hp, total ammo) for Yellow and Red. An automatic reload keeps the total."""
    return tuple((ship.hp, ship.loaded + ship.reserve) for ship in (env.yellow, env.red))


def match_result(winner: str | None, seat: int) -> float:
    """+1, 0 or -1 for the given seat. Zero while the round is running."""
    if winner is None or winner == "draw":
        return 0.0
    return 1.0 if winner == SEATS[seat] else -1.0


def reward_components(before, after, winner, seat: int, spec: GameSpec) -> np.ndarray:
    """Components for one decision from one seat, in COMPONENTS order."""
    enemy = 1 - seat
    return np.array((
        match_result(winner, seat),
        (before[enemy][0] - after[enemy][0]) / spec.hp,
        (before[seat][0] - after[seat][0]) / spec.hp,
        (before[seat][1] - after[seat][1]) / spec.total_ammo,
    ), dtype=np.float32)
