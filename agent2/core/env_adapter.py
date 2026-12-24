"""Headless access to the root engine.

The checked-in SpaceDuel.observations() calls an undefined observe(), so its
constructor raises. HeadlessDuel overrides only that method and inherits
reset() and step() unchanged. make_env() uses the engine's own observations
as soon as they work.

Schema assumptions. Ship snapshots, "agent", "opponent", "bullets" and
"position_m" come from the engine's code and docstring. No judge harness is
checked in, so these names are taken from agent1's adapter and are unverified:
"owner" on bullets, "elapsed_s", "time_remaining_s", "winner", "reason".
Snapshots are passed through untouched, including the engine's velocity_mps,
which lacks horizontal motion and holds metres per tick. Policies ignore it.
"""

from __future__ import annotations

import game_engine as engine

from .state_encoder import GameSpec

SEATS = ("yellow", "red")


def engine_spec() -> GameSpec:
    """Read every constant from the root engine instead of repeating it."""
    return GameSpec(
        fps=engine.FPS, repeat=engine.REPEAT, round_ticks=engine.ROUND_TICKS,
        cooldown=engine.COOLDOWN, reload=engine.RELOAD, bullet_step=engine.BULLET_STEP,
        width=engine.WIDTH, height=engine.HEIGHT, hud=engine.HUD, divider=engine.DIVIDER,
        ship_w=engine.SHIP_W, ship_h=engine.SHIP_H,
        bullet_w=engine.BULLET_W, bullet_h=engine.BULLET_H,
        hp=engine.HP, low_hp=engine.LOW_HP, mag=engine.MAG, reserve=engine.RESERVE,
    )


class HeadlessDuel(engine.SpaceDuel):
    def observations(self):
        ready = self.can_fire  # Covers the whole upcoming decision.
        ships = (self.yellow, self.red)

        def view(me, enemy):
            return {
                "agent": ships[me].snapshot(self.tick, ready[me]),
                "opponent": ships[enemy].snapshot(self.tick, ready[enemy]),
                "bullets": [
                    {"owner": ship.color, "position_m": (x, y),
                     "velocity_mps": (ship.direction * engine.BULLET_STEP * engine.FPS, 0.0)}
                    for ship in ships for x, y in ship.bullets
                ],
                "elapsed_s": self.tick / engine.FPS,
                "time_remaining_s": (engine.ROUND_TICKS - self.tick) / engine.FPS,
                "winner": self.winner,
                "reason": self.reason,
            }

        return view(0, 1), view(1, 0)


def make_env() -> engine.SpaceDuel:
    try:
        return engine.SpaceDuel()
    except NameError:
        return HeadlessDuel()
