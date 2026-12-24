"""Headless engine adapter and observation encoding for the duel agent."""

from copy import copy
from math import ceil
from operator import index
from random import Random

import numpy as np

from game_engine import (
    BULLET_STEP, BULLET_W, COOLDOWN, COOLDOWN_S, FPS, HEIGHT, HP, MAG,
    N_MOVES, RELOAD_S, RESERVE, ROUND_TICKS, SHIP_W, WIDTH, SpaceDuel,
)


ACTION_COUNT = 2 * N_MOVES
GRID_SHAPE = (4, 20, 30)
ROUND_SECONDS = ROUND_TICKS / FPS
MAX_BULLETS_PER_SIDE = ceil((WIDTH + BULLET_W) / (BULLET_STEP * COOLDOWN))
NUMERICAL_SIZE = 2 * 12 + 1 + 2 * MAX_BULLETS_PER_SIDE * 3


class AgentDuel(SpaceDuel):
    """Run the existing engine with pilot-centric decision observations."""

    def reset(self):
        self._step_origin = None
        return super().reset()

    def step(self, yellow_action, red_action):
        previous_origin = self._step_origin
        self._step_origin = (
            self.tick,
            (self.yellow.x, self.yellow.y),
            (self.red.x, self.red.y),
        )
        try:
            return super().step(yellow_action, red_action)
        except Exception:
            self._step_origin = previous_origin
            raise

    def observations(self):
        yellow_can_fire, red_can_fire = self.can_fire
        yellow = self.yellow.snapshot(self.tick, yellow_can_fire)
        red = self.red.snapshot(self.tick, red_can_fire)
        if self._step_origin is not None:
            start_tick, yellow_start, red_start = self._step_origin
            seconds = (self.tick - start_tick) / FPS
            if seconds > 0:
                for ship, (x0, y0) in ((yellow, yellow_start), (red, red_start)):
                    x, y = ship["position_m"]
                    ship["velocity_mps"] = ((x - x0) / seconds, (y - y0) / seconds)

        bullets = [
            {
                "owner": ship.color,
                "position_m": (x, y),
                "velocity_mps": (ship.direction * BULLET_STEP * FPS, 0.0),
            }
            for ship in (self.yellow, self.red)
            for x, y in ship.bullets
        ]
        common = {
            "elapsed_s": self.tick / FPS,
            "time_remaining_s": (ROUND_TICKS - self.tick) / FPS,
            "winner": self.winner,
            "reason": self.reason,
        }
        return (
            dict(common, agent=yellow, opponent=red, bullets=bullets),
            dict(common, agent=red.copy(), opponent=yellow.copy(),
                 bullets=[bullet.copy() for bullet in bullets]),
        )

    def fork(self):
        """Clone mutable simulation state for an independent headless rollout."""
        branch = copy(self)
        branch.screen = None
        branch.log_seconds = False
        branch.yellow = copy(self.yellow)
        branch.red = copy(self.red)
        branch.yellow.bullets = self.yellow.bullets.copy()
        branch.red.bullets = self.red.bullets.copy()
        return branch


def legal_actions(can_fire: bool) -> np.ndarray:
    """Return IDs in engine move order, with even IDs denoting no fire."""
    return np.arange(0, ACTION_COUNT, 1 if can_fire else 2, dtype=np.int64)


def decode_action(action_id: int) -> tuple[int, bool]:
    """Convert a joint-matrix row or column ID to an engine action."""
    action_id = index(action_id)
    if not 0 <= action_id < ACTION_COUNT:
        raise ValueError(f"Action ID must be in 0..{ACTION_COUNT - 1}")
    move, fire = divmod(action_id, 2)
    return move, bool(fire)


def encode_observation(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    """Normalize features and rasterize entities with the observer on the left."""
    own = observation["agent"]
    opponent = observation["opponent"]
    mirrored = own["color"] == "red"
    numerical = []
    spatial = np.zeros(GRID_SHAPE, dtype=np.float32)
    _, height, width = GRID_SHAPE

    def position(entity: dict, entity_width: float) -> tuple[float, float]:
        x, y = entity["position_m"]
        if mirrored:
            x = WIDTH - x - entity_width
        return x / WIDTH, y / HEIGHT

    def mark(channel: int, x: float, y: float) -> None:
        row = min(height - 1, max(0, int(y * height)))
        column = min(width - 1, max(0, int(x * width)))
        spatial[channel, row, column] = 1.0

    for channel, ship in enumerate((own, opponent)):
        x, y = position(ship, SHIP_W)
        vx, vy = ship["velocity_mps"]
        mark(channel, x, y)
        numerical.extend((
            x, y, (-vx if mirrored else vx) / FPS, vy / FPS,
            ship["hp"] / HP, ship["double_damage"],
            ship["ammo_in_magazine"] / MAG, ship["reserve_ammo"] / RESERVE,
            ship["total_ammo"] / (MAG + RESERVE),
            ship["cooldown_remaining_s"] / COOLDOWN_S,
            ship["reload_remaining_s"] / RELOAD_S,
            ship["can_fire"],
        ))
    numerical.append(observation["time_remaining_s"] / ROUND_SECONDS)

    bullet_positions = ([], [])
    for bullet in observation["bullets"]:
        side = int(bullet["owner"] != own["color"])
        x, y = position(bullet, BULLET_W)
        mark(2 + side, x, y)
        bullet_positions[side].append((x, y, 1.0))
    for positions in bullet_positions:
        # The engine lists each owner's projectiles from oldest to newest.
        for item in positions[:MAX_BULLETS_PER_SIDE]:
            numerical.extend(item)
        numerical.extend([0.0] * (3 * max(0, MAX_BULLETS_PER_SIDE - len(positions))))

    return np.asarray(numerical, dtype=np.float32), spatial


def history_window(history, history_steps: int) -> tuple[np.ndarray, int]:
    """Keep the newest observations in chronological order, then zero-pad."""
    if history_steps < 1:
        raise ValueError("history_steps must be at least 1")
    recent = list(history)[-history_steps:]
    length = len(recent)
    window = np.zeros((history_steps, NUMERICAL_SIZE), dtype=np.float32)
    if length:
        window[:length] = recent
    return window, length


class RandomAgent:
    """Uniform random policy over the currently legal engine actions."""

    def __init__(self, seed: int | None = None):
        self._rng = Random(seed)

    def reset(self):
        """A new round needs no history reset."""

    def act(self, observation: dict) -> tuple[int, bool]:
        actions = legal_actions(observation["agent"]["can_fire"])
        return decode_action(self._rng.choice(actions))
