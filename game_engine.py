"""Space Duel for two policies. The headless engine uses only the standard library.

    env = SpaceDuel()
    yellow, red = env.reset()
    while not env.done:
        (yellow, red), reward, done = env.step((1, True), (0, False))

Each pilot gets a dict. For example, yellow["agent"]["position_m"] and
yellow["opponent"]["velocity_mps"] are pairs. yellow["bullets"] holds every
active shot. One arena unit is one simulated metre. Positions are upper-left
corners in world coordinates. Right is +x and down is +y for both players.
Ship velocity is the displacement over the last decision divided by its
duration in seconds. Total ammo includes the loaded magazine.

Actions are (move_id, fire) relative to the pilot. Red receives -reward.
Use --watch for Pygame playback and one JSON snapshot per game second.
To log the same snapshots without a window, use SpaceDuel(log_seconds=True).
"""

import json


FPS, REPEAT = 90, 5
ROUND_TICKS = 100 * FPS
MAX_STEPS = ROUND_TICKS // REPEAT
COOLDOWN, RELOAD = FPS // 2, 5 * FPS
COOLDOWN_S, RELOAD_S = COOLDOWN / FPS, RELOAD / FPS
BULLET_STEP = 1  # metres per physics tick
WIDTH, HEIGHT, HUD, DIVIDER = 150, 100, 7, 1.25
SHIP_W, SHIP_H = 5.625, 6.875
BULLET_W, BULLET_H = 1.25, 1.875
X_RANGE = (WIDTH - DIVIDER) / 2 - SHIP_W
Y_RANGE = HEIGHT - HUD - SHIP_H
HP, LOW_HP, MAG, RESERVE = 10, 3, 30, 60

# Local (forward, down) displacement per tick. Preserve full speed on both axes.
MOVES = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1),
         (1, -1), (1, 1), (-1, -1), (-1, 1))
N_MOVES = len(MOVES)


class Ship:
    def __init__(self, direction, x):
        self.direction = direction
        self.color = "yellow" if direction == 1 else "red"
        self.x, self.y = x, 37.5
        self.vx = self.vy = 0.0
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
            x += self.direction * BULLET_STEP
            if (-BULLET_W < x - target.x < SHIP_W and
                    -BULLET_H < y - target.y < SHIP_H):
                hits += 1
            elif -BULLET_W < x < WIDTH:
                remaining.append((x, y))
        self.bullets = remaining
        return hits * (2 if self.hp <= LOW_HP else 1)

    def snapshot(self, tick, can_fire):
        """Return a dict snapshot of this ship's state and weapon timers.

        Args:
            tick: Current simulation tick (int, 0..ROUND_TICKS).
            can_fire: Whether this ship can fire during the upcoming decision
                step (bool, accounting for mid-step cooldown/reload expiry).

        Returns:
            dict with world-coordinate kinematics, health/double-damage state,
            ammo counts, and separate shooting-cooldown vs. reload timers.
        """
        return {
            "color": self.color,
            "position_m": (self.x, self.y),
            "velocity_mps": (self.vx, self.vy),
            "hp": self.hp,
            "double_damage": 0 < self.hp <= LOW_HP,
            "ammo_in_magazine": self.loaded,
            "reserve_ammo": self.reserve,
            "total_ammo": self.loaded + self.reserve,
            "cooldown_remaining_s": max(0, self.next_shot - tick) / FPS,
            "reload_remaining_s": max(0, self.reload_at - tick) / FPS,
            "can_fire": can_fire,
        }


class SpaceDuel:
    def __init__(self, log_seconds=False):
        self.log_seconds = log_seconds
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

    @property
    def can_fire(self):
        """Yellow and Red fire masks for the upcoming action, including mid-action reloads."""
        if self.done:
            return False, False
        last = min(self.tick + REPEAT, ROUND_TICKS - 1)
        return self.yellow.ready_by(last), self.red.ready_by(last)

    def observations(self):
        return observe(self.yellow, self.red, self.tick), observe(self.red, self.yellow, self.tick)

    def step(self, yellow_action, red_action):
        """Return ((yellow_obs, red_obs), yellow_reward, done) after up to five ticks.

        Reward is 0.1 per net HP dealt, plus +1/0/-1 for a win/draw/loss.
        On termination inspect self.winner and self.reason, then call reset().
        """
        if self.done:
            raise RuntimeError("Round finished. Call reset() before step().")
        ym, yf = yellow_action
        rm, rf = red_action
        if not (0 <= ym < N_MOVES and 0 <= rm < N_MOVES):
            raise ValueError("Move IDs must be in 0..8")
        y_move, r_move = MOVES[ym], MOVES[rm]
        y, r = self.yellow, self.red
        start, y0, r0 = self.tick, y.y, r.y
        old_lead = y.hp - r.hp

        for _ in range(REPEAT):
            self.tick += 1
            y.move(*y_move)
            r.move(*r_move)
            to_red, to_yellow = y.advance(r), r.advance(y)
            y.hp = max(0, y.hp - to_yellow)
            r.hp = max(0, r.hp - to_red)

            if not y.hp or not r.hp:
                self.reason = "knockout"
                break
            if self.tick >= ROUND_TICKS:
                self.reason = "timeout"
                break
            y.weapon(self.tick, yf)
            r.weapon(self.tick, rf)
            if y.loaded + y.reserve + r.loaded + r.reserve == 0:
                self.reason = "ammo"
                break

        y.vy = (y.y - y0) / (self.tick - start)
        r.vy = (r.y - r0) / (self.tick - start)
        lead = y.hp - r.hp
        reward = 0.1 * (lead - old_lead)  # Net HP damage this decision.
        if self.done:
            self.winner = "yellow" if lead > 0 else "red" if lead < 0 else "draw"
            reward += (lead > 0) - (lead < 0)
        return self.observations(), reward, self.done

    def render(self):
        """Optional playback at game speed. Return False if the window is closed."""
        import pygame as pg

        if self.screen is None:
            pg.display.init()
            pg.font.init()
            self.screen = pg.display.set_mode((1200, 800))
            pg.display.set_caption("Space Duel")
            self.font, self.clock = pg.font.Font(None, 32), pg.time.Clock()
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.close()
                return False

        screen = self.screen
        screen.fill((5, 9, 22))
        pg.draw.rect(screen, (30, 40, 62), (595, 56, 10, 744))
        for ship, color in ((self.yellow, (255, 220, 55)), (self.red, (255, 85, 85))):
            x, y, d = round(8 * ship.x), round(8 * ship.y), ship.direction
            tail = x if d == 1 else x + 45
            points = [(tail, y), (tail + 45*d, y + 27), (tail, y + 55), (tail + 10*d, y + 27)]
            pg.draw.polygon(screen, color, points)
            for bx, by in ship.bullets:
                pg.draw.rect(screen, color, (round(8*bx), round(8*by), 10, 15))
            label = f"HP {ship.hp}    Ammo {ship.loaded}/{ship.reserve}"
            if ship.reload_at:
                label += f"    Reload {(ship.reload_at - self.tick)/FPS:.1f}s"
            status = self.font.render(label, True, color)
            screen.blit(status, (16 if d == 1 else 1184 - status.get_width(), 16))
        title = f"{(ROUND_TICKS - self.tick)/FPS:.1f}s"
        if self.done:
            title = f"{self.winner.upper()}  ({self.reason})"
        clock = self.font.render(title, True, (245, 247, 255))
        screen.blit(clock, clock.get_rect(center=(600, 28)))
        pg.display.flip()
        self.clock.tick(FPS // REPEAT)
        return True

    def close(self):
        if self.screen is not None:
            import pygame as pg
            pg.display.quit()
            self.screen = None


if __name__ == "__main__":
    import random
    import sys

    env, rng = SpaceDuel(), random.Random(42)
    watch = "--watch" in sys.argv
    while not env.done:
        env.step((rng.randrange(N_MOVES), True), (rng.randrange(N_MOVES), True))
        if watch and not env.render():
            break
    if env.done:
        print(f"{env.winner} ({env.reason}) | HP {env.yellow.hp}-{env.red.hp} | {env.tick/FPS:.2f}s")
        if env.screen is not None:  # Show the result only during interactive playback.
            for _ in range(5 * FPS // REPEAT):
                if not env.render():
                    break
    env.close()
