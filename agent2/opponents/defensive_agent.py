"""Keeps its distance, drifts, dodges, and only takes easy shots."""

from .base import ScriptedPilot


class DefensiveEvader(ScriptedPilot):
    name = "defensive"

    def __init__(self, spec, seed=None, depth=0.1, fire_rate=0.3, drift_every=12, **pilot):
        self.depth, self.fire_rate, self.drift_every = depth, fire_rate, drift_every
        super().__init__(spec, seed, **pilot)

    def reset(self):
        self.clock = 0
        self.home_y = self.spec.hud + self.spec.y_range / 2

    def plan(self, view):
        if self.clock % self.drift_every == 0:
            self.home_y = self.rng.uniform(self.spec.hud, self.spec.hud + self.spec.y_range)
        self.clock += 1
        move = self.evade(view, self.steer(view, self.depth * self.spec.x_range, self.home_y))
        lined_up = self.aligned(view.enemy_y - view.y)
        return move, lined_up and self.rng.random() < self.fire_rate
