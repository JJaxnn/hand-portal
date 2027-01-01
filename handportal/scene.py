"""Turns hands into things to draw.

Everything here is in "frame heights": y runs 0..1 downwards, x runs 0..aspect.
Line geometry is packed as rows of x0, y0, x1, y1, width, r, g, b, a.
"""

import math

import cv2
import numpy as np

from .tracking import BONES, INDEX, THUMB, TIPS

LEFT_COLOR = (0.34, 0.85, 0.79)
RIGHT_COLOR = (0.94, 0.64, 0.27)
WHITE = (0.93, 0.93, 0.93)  # just under the bloom threshold
EMPTY = np.zeros((0, 9), "f4")


def hand_color(hand):
    return LEFT_COLOR if hand.label == "Left" else RIGHT_COLOR


def approach(current, target, rate, dt):
    """Frame rate independent easing."""
    return current + (target - current) * (1 - math.exp(-rate * dt))


def portal_polygon(hands, shape):
    """Corners of the portal, or None when the hands don't make one."""
    if shape == 0:
        if len(hands) < 2:
            return None
        a, b = sorted(hands, key=lambda h: h.palm[0])
        poly = [a.points[INDEX], b.points[INDEX], b.points[THUMB], a.points[THUMB]]
        return np.array(poly, "f4")
    if not hands:
        return None
    tips = np.concatenate([h.points[TIPS] for h in hands]).astype("f4")
    return cv2.convexHull(tips).reshape(-1, 2)


def segments(p0, p1, width, color, alpha=1.0):
    out = np.empty((len(p0), 9), "f4")
    out[:, 0:2] = p0
    out[:, 2:4] = p1
    out[:, 4] = width
    out[:, 5:8] = color
    out[:, 8] = alpha
    return out


def tracking_overlay(hands):
    rows = []
    bones = np.array(BONES)
    for hand in hands:
        color = hand_color(hand)
        p = hand.points
        thick = float(np.clip(hand.size * 0.022, 0.0016, 0.006))
        a, b = p[bones[:, 0]], p[bones[:, 1]]
        rows.append(segments(a, b, thick * 2.0, (0, 0, 0), 0.45))
        rows.append(segments(a, b, thick, color, 0.95))
        rows.append(segments(p, p, thick * 2.1, (0.05, 0.05, 0.06)))
        rows.append(segments(p, p, thick * 1.5, WHITE))
        tips = p[TIPS]
        rows.append(segments(tips, tips, thick * 3.8, color))
        rows.append(segments(tips, tips, thick * 2.0, WHITE))
    return np.concatenate(rows) if rows else EMPTY


class Portal:
    def __init__(self):
        self.polygon = None
        self.open = 0.0

    def update(self, hands, settings, dt):
        poly = portal_polygon(hands, settings.shape) if settings.portal else None
        if poly is not None:
            self.polygon = poly
        self.open = approach(self.open, 0.0 if poly is None else 1.0, 14, dt)
        if self.open < 0.01 and poly is None:
            self.polygon = None


class BlackHole:
    """Follows the hands. Closing them squeezes and freezes it, opening sets it off."""

    BASE = 0.045  # Schwarzschild radius at size 1
    REACH = 11.0  # how far out the shader looks, in radii
    HELD_SIZE = 0.2
    CLOSE_TIME = 0.1  # ignore single frames where the fingers look curled
    LOST_TIME = 1.5

    def __init__(self):
        self.pos = None
        self.radius = 0.0
        self.velocity = 0.0
        self.roll = 0.0
        self.phase = 0.0
        self.spin = 0.0
        self.held = False
        self.timer = 0.0
        self.burst = 0.0
        self.glow = 0.0
        self.wave = None  # seconds since it was let go
        self.released = False  # True for the one frame it goes off

    @property
    def visible(self):
        return self.pos is not None and self.radius > 0.002

    def _grip(self, hands, dt):
        self.released = False
        if not hands:
            # a fist is easy to lose track of, so don't let go right away
            self.timer += dt
            if self.held and self.timer > self.LOST_TIME:
                self.held = False
            return
        limit = 0.35 if self.held else 0.65
        closed = all(h.grip > limit for h in hands)
        if closed == self.held:
            self.timer = 0.0
            return
        self.timer += dt
        if self.timer >= self.CLOSE_TIME:
            self.timer = 0.0
            self.held = closed
            if not closed:
                self.released = True
                self.burst = 1.0
                self.wave = 0.0

    def _aim(self, hands, settings, aspect):
        """Where the hands want it: position, scale and roll."""
        centre = np.array([aspect / 2, 0.5])
        if not settings.hole_follow:
            return centre, 1.0, 0.0
        if len(hands) >= 2:
            a, b = sorted((h.palm for h in hands[:2]), key=lambda p: p[0])
            span = b - a
            scale = float(np.clip(np.linalg.norm(span) / 0.8, 0.4, 1.8))
            return (a + b) / 2, scale, math.atan2(span[1], span[0])
        if hands:
            hand = hands[0]
            up = (hand.points[9] - hand.points[0]) / hand.size
            spread = np.linalg.norm(hand.points[TIPS] - hand.palm, axis=1).mean() / hand.size
            scale = float(np.clip(spread, 0.35, 1.2))
            return hand.palm + up * hand.size * 1.9, scale, math.atan2(up[0], -up[1])
        return self.pos, 1.0, 0.0

    def update(self, hands, settings, aspect, dt):
        if self.pos is None:
            self.pos = np.array([aspect / 2, 0.5])
        if settings.hole:
            self._grip(hands, dt)
        else:
            self.held = self.released = False
            self.burst = 0.0
            self.wave = None

        target, scale, roll = self._aim(hands, settings, aspect)
        spin = settings.hole_spin * (1 + 3 * self.burst)
        if self.held:
            target, scale, roll, spin = self.pos, self.HELD_SIZE, self.roll, 0.0
        target = np.clip(target, [0.05, 0.05], [aspect - 0.05, 0.95])

        self.pos = approach(self.pos, target, 9, dt)
        self.roll = approach(self.roll, roll, 7, dt)
        self.spin = approach(self.spin, spin, 7, dt)
        self.phase += dt * self.spin

        # a spring, so letting go overshoots a bit before it settles
        size = self.BASE * settings.hole_size * scale * (1 + 0.45 * self.burst)
        size = size if settings.hole else 0.0
        for _ in range(4):
            step = dt / 4
            self.velocity += ((size - self.radius) * 110 - self.velocity * 15) * step
            self.radius = max(self.radius + self.velocity * step, 0.0)

        # the further the hands are apart, the brighter it gets
        wide = 0.0 if self.held else float(np.clip(scale - 0.8, 0, 1)) * 0.5
        self.glow = approach(self.glow, 0.12 + wide, 5, dt)
        self.burst *= math.exp(-1.9 * dt)
        if self.wave is not None:
            self.wave += dt
            if self.wave > 1.4:
                self.wave = None


class Sparks:
    def __init__(self, capacity=1600, seed=None):
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((capacity, 2), "f4")
        self.vel = np.zeros((capacity, 2), "f4")
        self.color = np.zeros((capacity, 3), "f4")
        self.life = np.zeros(capacity, "f4")
        self.next = 0
        self.debt = 0.0
        self.last_tips = {}

    def emit(self, origin, velocity, color, count):
        idx = (self.next + np.arange(count)) % len(self.life)
        self.next = (self.next + count) % len(self.life)
        angle = self.rng.uniform(0, 2 * math.pi, count)
        speed = self.rng.exponential(0.09, count)
        self.pos[idx] = origin
        self.vel[idx] = velocity * 0.35 + np.stack([np.cos(angle), np.sin(angle)], 1) * speed[:, None]
        self.color[idx] = color
        self.life[idx] = self.rng.uniform(0.5, 1.5, count)

    def explode(self, origin, count=420):
        self.emit(origin, np.zeros(2), (1.0, 0.72, 0.42), count)
        idx = (self.next - count + np.arange(count)) % len(self.life)
        angle = self.rng.uniform(0, 2 * math.pi, count)
        speed = self.rng.uniform(0.7, 2.2, count)
        direction = np.stack([np.cos(angle), np.sin(angle)], 1)
        self.vel[idx] = direction * speed[:, None]
        # start outside the radius where sparks get swallowed
        self.pos[idx] += direction * 0.12

    def update(self, hands, active, hole, dt):
        if active and hands:
            self.debt += dt * 70
            count = int(self.debt)
            self.debt -= count
            tips_now = {}
            for hand in hands:
                before = self.last_tips.get(hand.label)
                tips = hand.points[TIPS]
                vel = np.zeros_like(tips) if before is None else (tips - before) / max(dt, 1e-3)
                tips_now[hand.label] = tips
                if count:
                    for tip, v in zip(tips, np.clip(vel, -3, 3)):
                        self.emit(tip, v, hand_color(hand), count)
            self.last_tips = tips_now
        else:
            self.last_tips = {}

        if active and hole is not None and hole.released:
            self.explode(hole.pos)

        alive = self.life > 0
        if not alive.any():
            return EMPTY
        if hole is not None:
            to = hole.pos - self.pos
            dist = np.linalg.norm(to, axis=1, keepdims=True) + 1e-4
            pull = 0.16 * hole.radius / 0.045 / np.maximum(dist * dist, 0.004)
            self.vel += (to / dist * np.minimum(pull, 12) * dt).astype("f4")
            # a little sideways push makes them orbit instead of falling straight in
            side = np.stack([-to[:, 1], to[:, 0]], 1) / dist
            self.vel += (side * np.minimum(pull, 12) * 0.35 * dt).astype("f4")
            self.life[dist[:, 0] < hole.radius * 2.2] = 0
            self.vel *= math.exp(-0.5 * dt)
        else:
            self.vel[:, 1] += 0.25 * dt
            self.vel *= math.exp(-1.6 * dt)
        self.pos += self.vel * dt
        self.life -= dt

        alive = self.life > 0
        p = self.pos[alive]
        fade = np.clip(self.life[alive] * 1.5, 0, 1)
        return segments(p, p - self.vel[alive] * 0.03, 0.0022, self.color[alive], fade)


class Lightning:
    STEPS = 24

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.timer = 0.0
        self.noise = None

    def _reroll(self):
        # midpoint displacement for the five bolts at once
        n = self.STEPS + 1
        y = np.zeros((5, n))
        span, amp = self.STEPS, 1.0
        x = np.arange(n)
        while span >= 3:
            knots = np.arange(0, n, span)
            values = self.rng.uniform(-amp, amp, (5, len(knots)))
            values[:, 0] = values[:, -1] = 0
            for row in range(5):
                y[row] += np.interp(x, knots, values[row])
            span //= 2
            amp *= 0.55
        self.noise = y

    def update(self, hands, dt):
        if len(hands) < 2:
            return EMPTY
        self.timer -= dt
        if self.noise is None or self.timer <= 0:
            self._reroll()
            self.timer = 0.045
        a, b = hands[0].points[TIPS], hands[1].points[TIPS]
        along = b - a
        length = np.linalg.norm(along, axis=1, keepdims=True) + 1e-6
        normal = np.stack([-along[:, 1], along[:, 0]], 1) / length
        t = np.linspace(0, 1, self.STEPS + 1)
        offset = self.noise * length * 0.11
        pts = a[:, None] + along[:, None] * t[None, :, None] + normal[:, None] * offset[..., None]
        p0, p1 = pts[:, :-1].reshape(-1, 2), pts[:, 1:].reshape(-1, 2)
        glow = segments(p0, p1, 0.010, (0.25, 0.35, 1.0), 0.35)
        core = segments(p0, p1, 0.0022, (0.85, 0.92, 1.0), 1.0)
        return np.concatenate([glow, core])


class LightPainting:
    """Pinch to draw in the air. Strokes fade on their own."""

    LIFE = 7.0
    ON, OFF = 0.20, 0.32

    def __init__(self, capacity=3000):
        self.rows = np.zeros((capacity, 9), "f4")
        self.age = np.full(capacity, self.LIFE, "f4")
        self.next = 0
        self.pens = {}

    def clear(self):
        self.age[:] = self.LIFE
        self.pens = {}

    def update(self, hands, active, dt):
        self.age += dt
        pens = {}
        for hand in hands if active else []:
            last = self.pens.get(hand.label)
            limit = self.ON if last is None else self.OFF
            if hand.pinch > limit or hand.grip > 0.5:
                continue
            tip = (hand.points[THUMB] + hand.points[INDEX]) / 2
            if last is not None and np.linalg.norm(tip - last) < 0.004:
                tip = last
            elif last is not None and np.linalg.norm(tip - last) < 0.35:
                self.rows[self.next] = (*last, *tip, 0.004, *hand_color(hand), 1.0)
                self.age[self.next] = 0.0
                self.next = (self.next + 1) % len(self.rows)
            pens[hand.label] = tip
        self.pens = pens

        alive = self.age < self.LIFE
        if not alive.any():
            return EMPTY
        core = self.rows[alive]
        core[:, 8] = np.clip((self.LIFE - self.age[alive]) / 2.0, 0, 1)
        halo = core.copy()
        halo[:, 4] = 0.018
        halo[:, 8] *= 0.3
        return np.concatenate([halo, core])


class Circles:
    """Spinning circles in front of open palms."""

    def __init__(self):
        self.slots = {}

    def update(self, hands, active, dt):
        seen = {h.label: h for h in hands} if active else {}
        for label in set(self.slots) | set(seen):
            slot = self.slots.setdefault(label, {"open": 0.0})
            hand = seen.get(label)
            wanted = 0.0
            if hand is not None:
                slot["center"] = hand.palm
                slot["radius"] = hand.size * 1.55
                slot["plane"] = hand.plane()
                wanted = 1.0 - hand.grip
            slot["open"] = approach(slot["open"], wanted, 8, dt)
        self.slots = {k: v for k, v in self.slots.items() if v["open"] > 0.01 or k in seen}
        # a palm seen edge-on would stretch to infinity
        return [
            s for s in self.slots.values()
            if s["open"] > 0.01 and "plane" in s and abs(np.linalg.det(s["plane"])) > 0.15
        ]  # fmt: skip


class GestureTrigger:
    """Fires once when a gesture has been held long enough."""

    def __init__(self, hold=0.6):
        self.hold = hold
        self.current = ""
        self.since = 0.0
        self.fired = False

    def update(self, hands, now):
        seen = {h.gesture for h in hands}
        gesture = next((g for g in ("rock", "peace") if g in seen), "")
        if gesture != self.current:
            self.current, self.since, self.fired = gesture, now, False
        elif gesture and not self.fired and now - self.since >= self.hold:
            self.fired = True
            return gesture
        return ""
