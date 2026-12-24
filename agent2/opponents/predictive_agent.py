"""Aims where the target will be when a shot arrives."""

from .tracker_agent import TargetTracker


class PredictiveTracker(TargetTracker):
    name = "predictive"

    def __init__(self, spec, seed=None, lead=1.0, smoothing=0.5, **tracker):
        self.lead, self.smoothing = lead, smoothing
        super().__init__(spec, seed, **tracker)

    def reset(self):
        self.last = None
        self.velocity = 0.0  # Estimated target dy per tick.

    def aim_y(self, view):
        spec = self.spec
        if self.last is not None:
            y, time_left = self.last
            ticks = (time_left - view.time_left) * spec.fps
            if ticks > 0:
                observed = (view.enemy_y - y) / ticks
                self.velocity += self.smoothing * (observed - self.velocity)
        self.last = view.enemy_y, view.time_left
        flight = max(0.0, view.enemy_x - view.x - spec.ship_w) / spec.bullet_step
        aim = view.enemy_y + self.lead * self.velocity * flight
        return min(spec.height - spec.ship_h, max(spec.hud, aim))
