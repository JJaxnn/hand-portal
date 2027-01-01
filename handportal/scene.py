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
    BASE = 0.045  # Schwarzschild radius at size 1
    REACH = 11.0  # how far out the shader bends light, in radii

    def __init__(self):
        self.pos = None
        self.radius = 0.0
        self.roll = 0.0
        self.phase = 0.0

    @property
    def visible(self):
        return self.pos is not None and self.radius > 0.002

    def update(self, hands, settings, aspect, dt):
        if self.pos is None:
            self.pos = np.array([aspect / 2, 0.5])
        target, scale, roll = self.pos, 1.0, 0.0
        if not settings.hole_follow:
            target = np.array([aspect / 2, 0.5])
        elif len(hands) >= 2:
            a, b = sorted((h.palm for h in hands[:2]), key=lambda p: p[0])
            span = b - a
            target = (a + b) / 2
            scale = float(np.clip(np.linalg.norm(span) / 0.8, 0.4, 1.8))
            roll = math.atan2(span[1], span[0])
        elif hands:
            hand = hands[0]
            up = (hand.points[9] - hand.points[0]) / hand.size
            # opening the hand lets it grow, closing it squeezes it down
            spread = np.linalg.norm(hand.points[TIPS] - hand.palm, axis=1).mean() / hand.size
            target = hand.palm + up * hand.size * 1.9
            scale = float(np.clip(spread, 0.35, 1.2))
            roll = math.atan2(up[0], -up[1])
        target = np.clip(target, [0.05, 0.05], [aspect - 0.05, 0.95])

        self.pos = approach(self.pos, target, 9, dt)
        self.roll = approach(self.roll, roll, 7, dt)
        size = self.BASE * settings.hole_size * scale if settings.hole else 0.0
        self.radius = approach(self.radius, size, 6, dt)
        self.phase += dt * settings.hole_spin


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


class GestureTrigger:
    """Fires once when a gesture has been held long enough."""

    def __init__(self, hold=0.6):
        self.hold = hold
        self.current = ""
        self.since = 0.0
        self.fired = False

    def update(self, hands, now):
        seen = {h.gesture for h in hands}
        gesture = next((g for g in ("fist", "peace") if g in seen), "")
        if gesture != self.current:
            self.current, self.since, self.fired = gesture, now, False
        elif gesture and not self.fired and now - self.since >= self.hold:
            self.fired = True
            return gesture
        return ""
