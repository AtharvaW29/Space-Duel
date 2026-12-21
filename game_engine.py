"""Space Duel for two policies. Only NumPy is needed for training.

    env = SpaceDuel()
    yellow, red = env.reset()
    while not env.done:
        (yellow, red), reward, done = env.step((1, True), (0, False))

Actions are (move_id, fire). Both pilots see themselves on the left.
Read env.can_fire before acting. When False, skip that pilot's fire head.
Reward belongs to Yellow. Red receives -reward. The last observation entry
is the remaining fraction of the 100-second match. See observe() for the rest.
Run this file for a sample duel, or add --watch for an optional Pygame preview.
"""

import numpy as np


FPS, REPEAT = 90, 5
ROUND_TICKS = 100 * FPS
MAX_STEPS = ROUND_TICKS // REPEAT
COOLDOWN, RELOAD = FPS // 2, 5 * FPS
WIDTH, HEIGHT, HUD, DIVIDER = 150, 100, 7, 1.25
SHIP_W, SHIP_H = 5.625, 6.875
BULLET_W, BULLET_H = 1.25, 1.875
X_RANGE = (WIDTH - DIVIDER) / 2 - SHIP_W
Y_RANGE = HEIGHT - HUD - SHIP_H
HP, LOW_HP, MAG, RESERVE = 10, 3, 30, 60

# Local (forward, down) displacement per tick. Preserve full speed on both axes.
MOVES = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1),
         (1, -1), (1, 1), (-1, -1), (-1, 1))
OBS_DIM, N_MOVES = 28, len(MOVES)


class Ship:
    def __init__(self, direction, x):
        self.direction = direction
        self.x, self.y, self.vy = x, 37.5, 0.0
        self.left = 0 if direction == 1 else (WIDTH + DIVIDER) / 2
        self.hp, self.loaded, self.reserve = HP, MAG, RESERVE
        self.next_shot = self.reload_at = 0
        self.bullets = []  # World coordinates of the upper-left corners.

    def move(self, dx, dy):
        self.x = min(self.left + X_RANGE, max(self.left, self.x + self.direction * dx))
        self.y = min(HEIGHT - SHIP_H, max(HUD, self.y + dy))

    def ready_by(self, tick):
        return self.loaded + self.reserve > 0 and max(self.next_shot, self.reload_at) <= tick

    def weapon(self, tick, fire):
        if self.reload_at and tick >= self.reload_at:
            self.loaded = min(MAG, self.reserve)
            self.reserve -= self.loaded
            self.reload_at = 0
        if fire and self.loaded and tick >= self.next_shot:
            x = self.x + (SHIP_W if self.direction == 1 else -BULLET_W)
            self.bullets.append((x, self.y + (SHIP_H - BULLET_H) / 2))
            self.loaded -= 1
            self.next_shot = tick + COOLDOWN
            if not self.loaded and self.reserve:
                self.reload_at = tick + RELOAD

    def advance(self, target):
        """Advance existing bullets and return damage before either ship loses HP."""
        if not self.bullets:
            return 0
        hits, remaining = 0, []
        for x, y in self.bullets:
            x += self.direction
            if (-BULLET_W < x - target.x < SHIP_W and
                    -BULLET_H < y - target.y < SHIP_H):
                hits += 1
            elif -BULLET_W < x < WIDTH:
                remaining.append((x, y))
        self.bullets = remaining
        return hits * (2 if self.hp <= LOW_HP else 1)


def observe(me, enemy, tick):
    """Return a fresh float32 vector. All coordinates are local to the pilot.

    0:5    own x/y, enemy dx/dy, enemy vertical velocity
    5:7    HP (self, enemy)
    7:11   magazine and reserve (self pair, enemy pair)
    11:15  cooldown and reload remaining (self pair, enemy pair)
    15:27  four incoming (dx, dy, present) triples, nearest first
    27     fraction of time remaining
    """
    local_x = me.x if me.direction == 1 else WIDTH - SHIP_W - me.x
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[:15] = (
        local_x / X_RANGE, (me.y - HUD) / Y_RANGE,
        me.direction * (enemy.x - me.x) / WIDTH, (enemy.y - me.y) / Y_RANGE, enemy.vy,
        me.hp / HP, enemy.hp / HP,
        me.loaded / MAG, me.reserve / RESERVE, enemy.loaded / MAG, enemy.reserve / RESERVE,
        max(0, me.next_shot - tick) / COOLDOWN, max(0, me.reload_at - tick) / RELOAD,
        max(0, enemy.next_shot - tick) / COOLDOWN, max(0, enemy.reload_at - tick) / RELOAD,
    )
    # A bullet travels at ship speed, so later shots cannot overtake earlier ones.
    # At most four fit in the arena at a firing interval of 45 ticks.
    i = 15
    for x, y in enemy.bullets:
        dx = me.direction * (x + BULLET_W / 2 - me.x - SHIP_W / 2)
        if dx <= -(SHIP_W + BULLET_W) / 2:  # Already passed the ship.
            continue
        dy = y + BULLET_H / 2 - me.y - SHIP_H / 2
        obs[i:i + 3] = (dx / WIDTH, dy / HEIGHT, 1.0)
        i += 3
    obs[27] = (ROUND_TICKS - tick) / ROUND_TICKS
    return obs


class SpaceDuel:
    def __init__(self):
        self.screen = None
        self.reset()

    def reset(self):
        """Start a round and return (yellow_obs, red_obs) in that order."""
        self.tick = 0
        self.winner = self.reason = None
        self.yellow, self.red = Ship(1, 12.5), Ship(-1, 87.5)
        return self.observations()

    @property
    def done(self):
        return self.reason is not None