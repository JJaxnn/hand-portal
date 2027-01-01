import numpy as np
import pytest

from handportal.scene import GestureTrigger, Sparks, portal_polygon, tracking_overlay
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
    [((1, 1, 1, 1), "open"), ((0, 0, 0, 0), "fist"), ((1, 1, 0, 0), "peace"), ((1, 0, 0, 0), "")],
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
    trigger, fist = GestureTrigger(hold=0.5), [hand(fingers=(0, 0, 0, 0))]
    fired = [trigger.update(fist, t / 10) for t in range(20)]
    assert fired.count("fist") == 1
    trigger.update([hand()], 2.1)
    fired = [trigger.update(fist, 2.2 + t / 10) for t in range(10)]
    assert fired.count("fist") == 1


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
