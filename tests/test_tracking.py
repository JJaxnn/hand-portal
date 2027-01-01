import numpy as np
import pytest

from handportal.scene import (
    BlackHole,
    Circles,
    GestureTrigger,
    LightPainting,
    Sparks,
    portal_polygon,
    tracking_overlay,
)
from handportal.settings import Settings
from handportal.tracking import INDEX, THUMB, TIPS, Hand, HandSmoother


def make_points(x=0.5, y=0.6, fingers=(1, 1, 1, 1)):
    """A rough upright hand: wrist at (x, y), fingers pointing up."""
    p = np.zeros((21, 2))
    p[0] = x, y
    for i in range(1, 5):
        p[i] = x - 0.03 * i, y - 0.03 * i
    for f in range(4):
        base = 5 + f * 4
        fx = x - 0.04 + 0.025 * f
        reach = (0.20, 0.26, 0.30, 0.34) if fingers[f] else (0.20, 0.24, 0.18, 0.14)
        for j, r in enumerate(reach):
            p[base + j] = fx, y - r
    return p


def hand(label="Left", **kw):
    return Hand(make_points(**kw), label, 0.9)


@pytest.mark.parametrize(
    "fingers, expected",
    [((1, 1, 1, 1), "open"), ((0, 0, 0, 0), "fist"), ((1, 1, 0, 0), "peace"), ((1, 0, 0, 1), "rock"), ((1, 0, 0, 0), "")],
)
def test_gestures(fingers, expected):
    assert hand(fingers=fingers).gesture == expected


def test_portal_corners_run_around_the_outline():
    left, right = hand(x=0.4), hand("Right", x=1.3)
    for hands in ([left, right], [right, left]):
        poly = portal_polygon(hands, 0)
        np.testing.assert_allclose(poly[0], left.points[INDEX], atol=1e-6)
        np.testing.assert_allclose(poly[1], right.points[INDEX], atol=1e-6)
        np.testing.assert_allclose(poly[2], right.points[THUMB], atol=1e-6)
        np.testing.assert_allclose(poly[3], left.points[THUMB], atol=1e-6)


def test_portal_needs_two_hands_unless_web():
    assert portal_polygon([hand()], 0) is None
    assert portal_polygon([], 1) is None
    assert len(portal_polygon([hand()], 1)) >= 3


def test_smoother_reduces_jitter():
    rng = np.random.default_rng(1)
    smoother, base = HandSmoother(), make_points()
    raw, out = [], []
    for i in range(120):
        noisy = base + rng.normal(0, 0.004, base.shape)
        raw.append(noisy[INDEX])
        out.append(smoother.update([(noisy, "Left", 0.9)], i / 30, 0.7)[0].points[INDEX])
    assert np.std(out[30:], axis=0).max() < 0.7 * np.std(raw[30:], axis=0).min()


def test_smoother_keeps_up_with_fast_moves():
    smoother = HandSmoother()
    for i in range(40):
        x = 0.3 + i * 0.03
        h = smoother.update([(make_points(x=x), "Left", 0.9)], i / 30, 0.5)[0]
    assert abs(h.points[0][0] - x) < 0.03


def test_smoother_does_not_swap_hands():
    smoother = HandSmoother()
    a, b = (make_points(x=0.4), "Left", 0.9), (make_points(x=1.2), "Right", 0.9)
    smoother.update([a, b], 0.0)
    hands = smoother.update([b, a], 0.033)
    assert hands[0].points[0][0] == pytest.approx(1.2)
    assert hands[1].points[0][0] == pytest.approx(0.4)


def test_smoother_bridges_short_dropouts_only():
    smoother = HandSmoother()
    smoother.update([(make_points(), "Left", 0.9)], 0.0)
    assert len(smoother.update([], 0.1)) == 1
    assert smoother.update([], 0.4) == []


def test_trigger_fires_once_per_hold():
    trigger, rock = GestureTrigger(hold=0.5), [hand(fingers=(1, 0, 0, 1))]
    fired = [trigger.update(rock, t / 10) for t in range(20)]
    assert fired.count("rock") == 1
    trigger.update([hand()], 2.1)
    fired = [trigger.update(rock, 2.2 + t / 10) for t in range(10)]
    assert fired.count("rock") == 1


def test_overlay_covers_every_joint():
    assert tracking_overlay([]).shape == (0, 9)
    rows = tracking_overlay([hand()])
    ends = {tuple(r) for r in rows[:, :2].round(4)}
    assert {tuple(p) for p in hand().points.astype("f4").round(4)} <= ends


def test_sparks_expire():
    sparks = Sparks(seed=1)
    assert len(sparks.update([hand()], True, None, 0.1)) > 0
    for _ in range(30):
        rows = sparks.update([], False, None, 0.1)
    assert len(rows) == 0
    assert len(TIPS) == 5


FIST = (0, 0, 0, 0)


def run_hole(hole, hands, seconds, settings=None):
    settings = settings or Settings(hole=True)
    released = 0
    for _ in range(round(seconds * 60)):
        hole.update(hands, settings, 16 / 9, 1 / 60)
        released += hole.released
    return released


def test_grip():
    assert hand().grip < 0.1
    assert hand(fingers=FIST).grip > 0.65


def test_closing_hands_squeezes_and_freezes_the_hole():
    hole = BlackHole()
    run_hole(hole, [hand(x=0.5), hand("Right", x=1.2)], 2)
    size = hole.radius
    run_hole(hole, [hand(x=0.5, fingers=FIST), hand("Right", x=1.2, fingers=FIST)], 1)
    assert hole.held and hole.radius < size * 0.4
    pos, phase = hole.pos.copy(), hole.phase
    run_hole(hole, [hand(x=0.2, fingers=FIST), hand("Right", x=0.9, fingers=FIST)], 0.5)
    np.testing.assert_allclose(hole.pos, pos, atol=1e-3)
    assert abs(hole.phase - phase) < 0.01


def test_opening_hands_sets_it_off_once():
    hole = BlackHole()
    opened = [hand(x=0.5), hand("Right", x=1.2)]
    assert run_hole(hole, opened, 2) == 0
    settled = hole.radius
    run_hole(hole, [hand(x=0.5, fingers=FIST)], 1)
    assert run_hole(hole, opened, 0.3) == 1
    assert hole.burst > 0.4
    run_hole(hole, opened, 0.2)
    assert hole.radius > settled
    assert run_hole(hole, opened, 4) == 0
    assert hole.radius == pytest.approx(settled, rel=0.05)


def test_one_open_hand_is_enough_to_keep_it_going():
    hole = BlackHole()
    run_hole(hole, [hand(x=0.5), hand("Right", x=1.2, fingers=FIST)], 1)
    assert not hole.held


def test_losing_a_fist_lets_go_quietly():
    hole = BlackHole()
    run_hole(hole, [hand(fingers=FIST)], 1)
    assert run_hole(hole, [], 1) == 0 and hole.held
    assert run_hole(hole, [], 1) == 0 and not hole.held


def test_painting_draws_while_pinching_and_fades():
    painting = LightPainting()
    pinched = []
    for i in range(10):
        h = hand(x=0.5 + i * 0.02)
        h.points[THUMB] = h.points[INDEX] + 0.005
        pinched.append(h)
    for h in pinched:
        rows = painting.update([h], True, 1 / 30)
    assert len(rows) == 2 * 9
    assert len(painting.update([hand()], True, 1 / 30)) == 2 * 9
    assert len(painting.update([], True, LightPainting.LIFE)) == 0


def test_circles_open_on_palms_and_close_on_fists():
    circles = Circles()
    for _ in range(60):
        shown = circles.update([hand()], True, 1 / 60)
    assert len(shown) == 1 and shown[0]["open"] > 0.9
    for _ in range(90):
        shown = circles.update([hand(fingers=FIST)], True, 1 / 60)
    assert shown == []
