"""Shared view and movement helpers for scripted pilots.

Scripted pilots see exactly what the learner sees: their own observation.
All coordinates are in the pilot's frame, where it shoots towards +x.
"""

from __future__ import annotations

import numpy as np

from ..core.action_mask import N_MOVES
from ..core.state_encoder import GameSpec, local_x

# (forward, down) for each engine move ID.
MOVES = np.array(((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 1), (-1, -1), (-1, 1)))
MOVE_ID = {tuple(move): index for index, move in enumerate(MOVES.tolist())}
assert len(MOVES) == N_MOVES


class PilotView:
    """Upper-left positions in the pilot's frame, plus the fields scripts use."""

    def __init__(self, spec: GameSpec, obs: dict):
        self.own, self.enemy = obs["agent"], obs["opponent"]
        mirrored = self.own["color"] == "red"
        x, y = self.own["position_m"]
        self.x, self.y = local_x(spec, x, spec.ship_w, mirrored), y
        x, y = self.enemy["position_m"]
        self.enemy_x, self.enemy_y = local_x(spec, x, spec.ship_w, mirrored), y
        self.can_fire = self.own.get("can_fire") is not False
        self.enemy_can_fire = self.enemy.get("can_fire") is not False
        self.hp_lead = self.own["hp"] - self.enemy["hp"]
        self.time_left = obs["time_remaining_s"]
        self.incoming = np.array([
            (local_x(spec, bullet["position_m"][0], spec.bullet_w, mirrored), bullet["position_m"][1])
            for bullet in obs["bullets"] if bullet["owner"] != self.own["color"]
        ], dtype=float).reshape(-1, 2)


class ScriptedPilot:
    """Base class. Subclasses implement plan(view) -> (move_id, fire).

    `focus` is the share of short spells in which the pilot notices incoming
    shots. At 1.0 a dodging pilot is almost impossible to hit.
    """

    name = "scripted"
    SPELL = 8  # Decisions between attention draws.

    def __init__(self, spec: GameSpec, seed: int | None = None, focus: float = 1.0):
        self.spec, self.focus = spec, focus
        self._attentive, self._spell = True, 0
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        """Clear per-match memory."""

    def plan(self, view: PilotView) -> tuple[int, bool]:
        raise NotImplementedError

    def act(self, obs: dict) -> tuple[int, bool]:
        view = PilotView(self.spec, obs)
        if self._spell == 0:
            self._attentive, self._spell = self.rng.random() < self.focus, self.SPELL
        self._spell -= 1
        move, fire = self.plan(view)
        return int(move), bool(fire and view.can_fire)

    def steer(self, view: PilotView, x: float, y: float) -> int:
        """Move towards an upper-left target, ignoring errors under half a decision."""
        slack = self.spec.repeat / 2
        dx, dy = x - view.x, y - view.y
        return MOVE_ID[(int(np.sign(dx)) if abs(dx) > slack else 0,
                        int(np.sign(dy)) if abs(dy) > slack else 0)]

    def aligned(self, offset: float, tolerance: float = 1.0) -> bool:
        """Whether a vertical ship offset is within a fraction of the hit window."""
        return abs(offset) < tolerance * (self.spec.ship_h + self.spec.bullet_h) / 2

    def impact_ticks(self, view: PilotView, horizon: int = 45) -> np.ndarray:
        """First tick each move is hit, or horizon + 1. Moves are held for two decisions."""
        spec = self.spec
        if not len(view.incoming):
            return np.full(N_MOVES, horizon + 1)
        ticks = np.arange(1, horizon + 1)
        held = np.minimum(ticks, 2 * spec.repeat)
        x = np.clip(view.x + MOVES[:, :1] * held, 0, spec.x_range)[..., None]
        y = np.clip(view.y + MOVES[:, 1:] * held, spec.hud, spec.height - spec.ship_h)[..., None]
        dx = view.incoming[:, 0] - spec.bullet_step * ticks[:, None] - x
        dy = view.incoming[:, 1] - y
        hit = ((-spec.bullet_w < dx) & (dx < spec.ship_w)
               & (-spec.bullet_h < dy) & (dy < spec.ship_h)).any(-1)
        return np.where(hit.any(1), hit.argmax(1) + 1, horizon + 1)

    def evade(self, view: PilotView, preferred: int) -> int:
        """Keep the preferred move if it is safe, else the closest safe one."""
        if not self._attentive:
            return preferred
        impact = self.impact_ticks(view)
        safe = impact == impact.max()
        distance = np.abs(MOVES - MOVES[preferred]).sum(1)
        return int(np.where(safe, distance, np.inf).argmin())
