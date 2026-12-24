"""Pilot observation -> (numerical vector, occupancy grid).

Everything is expressed in the acting pilot's frame: the pilot sits on the left
and shoots towards +x, whichever side it plays. World coordinates are upper-left
corners, so reflecting an object also subtracts its width.

Expected observation schema (one dict per pilot):
    agent, opponent    ship snapshots with color, position_m, hp and ammo fields
    bullets            dicts with owner (a ship color) and position_m
    time_remaining_s   seconds left in the round

Velocity is derived from successive positions, never read from velocity_mps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np

GRID_SHAPE = (4, 20, 30)  # self, opponent, outgoing bullets, incoming bullets
MAX_BULLETS = 4           # nearest shots kept per side in the numerical vector
_SHIP_FEATURES, _BULLET_FEATURES, _GLOBAL_FEATURES = 12, 4, 5
NUMERICAL_SIZE = 2 * _SHIP_FEATURES + _GLOBAL_FEATURES + 2 * MAX_BULLETS * _BULLET_FEATURES


@dataclass(frozen=True)
class GameSpec:
    """Arena geometry and timing, in metres and physics ticks."""

    fps: int
    repeat: int
    round_ticks: int
    cooldown: int
    reload: int
    bullet_step: float
    width: float
    height: float
    hud: float
    divider: float
    ship_w: float
    ship_h: float
    bullet_w: float
    bullet_h: float
    hp: int
    low_hp: int
    mag: int
    reserve: int

    @property
    def total_ammo(self) -> int:
        return self.mag + self.reserve

    @property
    def x_range(self) -> float:
        return (self.width - self.divider) / 2 - self.ship_w

    @property
    def y_range(self) -> float:
        return self.height - self.hud - self.ship_h

    @property
    def max_live_bullets(self) -> int:
        return ceil((self.width + self.bullet_w) / (self.bullet_step * self.cooldown))

    def to_dict(self) -> dict:
        return asdict(self)


def local_x(spec: GameSpec, x: float, object_width: float, mirrored: bool) -> float:
    """Upper-left x in the pilot's frame."""
    return spec.width - x - object_width if mirrored else x


class StateEncoder:
    """Stateful per pilot and per match, because velocity needs the last position."""

    def __init__(self, spec: GameSpec):
        self.spec = spec
        self.reset()

    def reset(self) -> None:
        self._last = None
        self._decisions = 0

    def _ticks_left(self, obs: dict) -> float:
        spec = self.spec
        if obs.get("time_remaining_s") is not None:
            return obs["time_remaining_s"] * spec.fps
        if obs.get("elapsed_s") is not None:
            return spec.round_ticks - obs["elapsed_s"] * spec.fps
        return max(0, spec.round_ticks - self._decisions * spec.repeat)

    def encode(self, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return float32 (NUMERICAL_SIZE,) and uint8 GRID_SHAPE arrays."""
        spec = self.spec
        own, opponent = obs["agent"], obs["opponent"]
        mirrored = own["color"] == "red"
        ticks_left = self._ticks_left(obs)
        grid = np.zeros(GRID_SHAPE, dtype=np.uint8)
        _, rows, cols = GRID_SHAPE
        cell_w, cell_h = spec.width / cols, spec.height / rows

        def mark(channel, x, y, w, h):
            left, top = max(0, int(x // cell_w)), max(0, int(y // cell_h))
            grid[channel, top:max(top + 1, ceil((y + h) / cell_h)),
                 left:max(left + 1, ceil((x + w) / cell_w))] = 1

        positions = []
        for channel, ship in enumerate((own, opponent)):
            x, y = ship["position_m"]
            x = local_x(spec, x, spec.ship_w, mirrored)
            positions.append((x, y))
            mark(channel, x, y, spec.ship_w, spec.ship_h)

        velocities = ((0.0, 0.0), (0.0, 0.0))
        if self._last is not None:
            last_positions, last_ticks = self._last
            elapsed = last_ticks - ticks_left
            if elapsed > 0:
                velocities = tuple(((x - px) / elapsed, (y - py) / elapsed)
                                   for (x, y), (px, py) in zip(positions, last_positions))
        self._last = (positions, ticks_left)
        self._decisions += 1

        features = []
        for ship, (x, y), (vx, vy) in zip((own, opponent), positions, velocities):
            loaded, reserve = ship["ammo_in_magazine"], ship["reserve_ammo"]
            can_fire = ship.get("can_fire")
            features += (
                x / spec.width, (y - spec.hud) / spec.y_range, vx, vy,
                ship["hp"] / spec.hp, float(0 < ship["hp"] <= spec.low_hp),
                loaded / spec.mag, reserve / spec.reserve,
                (loaded + reserve) / spec.total_ammo,
                ship.get("cooldown_remaining_s", 0.0) * spec.fps / spec.cooldown,
                ship.get("reload_remaining_s", 0.0) * spec.fps / spec.reload,
                1.0 if can_fire is None else float(can_fire),
            )

        (own_x, own_y), (opp_x, opp_y) = positions
        reach = spec.ship_h + spec.bullet_h
        dy = opp_y - own_y
        features += (
            (opp_x - own_x) / spec.width, dy / spec.height, max(-1.0, min(1.0, dy / (2 * reach))),
            (own["hp"] - opponent["hp"]) / spec.hp, ticks_left / spec.round_ticks,
        )

        shots = ([], [])  # (outgoing, incoming), as offsets between centres.
        for bullet in obs["bullets"]:
            incoming = bullet["owner"] != own["color"]
            x, y = bullet["position_m"]
            x = local_x(spec, x, spec.bullet_w, mirrored)
            mark(2 + incoming, x, y, spec.bullet_w, spec.bullet_h)
            target_x, target_y = positions[0] if incoming else positions[1]
            gap = (x + spec.bullet_w / 2) - (target_x + spec.ship_w / 2)
            if not incoming:
                gap = -gap
            if gap > -(spec.ship_w + spec.bullet_w) / 2:  # Has not passed its target.
                shots[incoming].append(
                    (gap, (y + spec.bullet_h / 2) - (target_y + spec.ship_h / 2)))
        for side in shots:
            side.sort()
            for gap, offset in side[:MAX_BULLETS]:
                features += (gap / spec.width, offset / spec.height,
                             max(-1.0, min(1.0, offset / (2 * reach))), 1.0)
            features += (0.0,) * (_BULLET_FEATURES * (MAX_BULLETS - len(side)))

        return np.array(features, dtype=np.float32), grid
