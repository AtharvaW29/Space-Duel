"""Pilots that lean on one legal mechanic each."""

from .base import ScriptedPilot


class MechanicsPilot(ScriptedPilot):
    """Modes:

    bait     draw shots from range, then rush while the enemy gun is not ready
    edge     hug the top or bottom wall and switch walls at random intervals
    divider  hold the centre line, where shots leave no time to react
    lead     trade until ahead (or until time is short), then only survive
    """

    name = "mechanics"
    MODES = ("bait", "edge", "divider", "lead")

    def __init__(self, spec, seed=None, mode="bait", patience=30, tolerance=1.0, late_s=20.0,
                 **pilot):
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        self.mode, self.patience, self.tolerance, self.late_s = mode, patience, tolerance, late_s
        super().__init__(spec, seed, **pilot)

    def reset(self):
        self.clock = 0
        self.top = bool(self.rng.integers(2))

    def plan(self, view):
        spec = self.spec
        front, back = spec.x_range, 0.1 * spec.x_range
        offset = view.enemy_y - view.y
        fire = self.aligned(offset, self.tolerance)
        x, y = 0.5 * front, view.enemy_y

        if self.mode == "bait":
            if view.enemy_can_fire:
                x = back
                # Sweep across the line of fire to invite a shot.
                self.clock += 1
                y = view.enemy_y + (spec.ship_h if self.clock // self.patience % 2 else -spec.ship_h)
            else:
                x = front
        elif self.mode == "edge":
            self.clock += 1
            if self.clock % self.patience == 0:
                self.top = bool(self.rng.integers(2))
            y = spec.hud if self.top else spec.height - spec.ship_h
        elif self.mode == "divider":
            x = front
        elif view.hp_lead > 0 and (view.hp_lead >= 2 or view.time_left < self.late_s):
            x, y = 0.0, spec.hud + spec.y_range / 2
            fire = fire and view.enemy_x > 1.2 * spec.width / 2
        elif view.hp_lead <= 0 and view.time_left < self.late_s:
            x = front

        return self.evade(view, self.steer(view, x, y)), fire
