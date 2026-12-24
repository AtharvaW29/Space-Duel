"""Matches the target's current height and shoots when lined up."""

from .base import ScriptedPilot


class TargetTracker(ScriptedPilot):
    name = "tracker"

    def __init__(self, spec, seed=None, advance=0.5, tolerance=1.0, lapse=0.0, dodge=False,
                 **pilot):
        self.advance = advance      # Preferred x as a fraction of the reachable range.
        self.tolerance = tolerance  # Fraction of the hit window that counts as lined up.
        self.lapse = lapse          # Chance of idling for one decision.
        self.dodge = dodge
        super().__init__(spec, seed, **pilot)

    def aim_y(self, view):
        return view.enemy_y

    def plan(self, view):
        if self.rng.random() < self.lapse:
            return 0, False
        target_y = self.aim_y(view)
        move = self.steer(view, self.advance * self.spec.x_range, target_y)
        if self.dodge:
            move = self.evade(view, move)
        return move, self.aligned(target_y - view.y, self.tolerance)
