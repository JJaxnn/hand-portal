import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).parent / "assets" / "hand_landmarker.task"

WRIST, THUMB, INDEX, MIDDLE, RING, PINKY = 0, 4, 8, 12, 16, 20
TIPS = [THUMB, INDEX, MIDDLE, RING, PINKY]
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]  # fmt: skip

TRACK_WIDTH = 640  # the model works at 192px, sending it full HD only costs time
HOLD = 0.15  # keep a hand alive this long when detection blinks


class OneEuro:
    """One Euro filter (Casiez et al. 2012) over a whole array of points."""

    def __init__(self, x, t, beta=8.0, d_cutoff=1.0):
        self.x = x
        self.dx = np.zeros_like(x)
        self.t = t
        self.beta = beta
        self.d_cutoff = d_cutoff

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, t, min_cutoff):
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        self.x = self.x + self._alpha(min_cutoff + self.beta * speed, dt) * (x - self.x)
        return self.x


@dataclass
class Hand:
    points: np.ndarray  # (21, 2), in frame heights, y down
    label: str
    score: float
    world: np.ndarray = None  # (21, 3), metres
    seen: float = 0.0
    filter: OneEuro = field(default=None, repr=False)

    @property
    def palm(self):
        return self.points[[0, 5, 9, 13, 17]].mean(axis=0)

    @property
    def size(self):
        """Wrist to middle knuckle. Doesn't change when the fingers curl."""
        return float(np.linalg.norm(self.points[9] - self.points[0])) + 1e-6

    @property
    def joints(self):
        # the 3D joints still read right when the hand points at the camera
        return self.points if self.world is None else self.world

    def reach(self):
        """Fingertip distance over middle joint distance, seen from the wrist.

        About 0.7 for a curled finger and 1.25 or more for a straight one.
        """
        d = np.linalg.norm(self.joints - self.joints[WRIST], axis=1)
        return np.array([d[tip] / max(d[tip - 2], 1e-6) for tip in TIPS[1:]])

    def extended(self):
        return [bool(r > 1.08) for r in self.reach()]

    @property
    def grip(self):
        """0 for an open hand, 1 for a fist."""
        return float(np.clip((1.2 - self.reach().mean()) / 0.4, 0, 1))

    @property
    def pinch(self):
        """Thumb to index distance, in hand sizes."""
        j = self.joints
        return float(np.linalg.norm(j[THUMB] - j[INDEX]) / (np.linalg.norm(j[9] - j[0]) + 1e-6))

    def plane(self):
        """2x2 matrix from palm coordinates to the image, squashed when the palm is tilted."""
        if self.world is None:
            return np.eye(2)
        up = self.world[9] - self.world[0]
        up = up / (np.linalg.norm(up) + 1e-9)
        side = self.world[5] - self.world[17]
        side = side - up * side.dot(up)
        side = side / (np.linalg.norm(side) + 1e-9)
        return np.array([[side[0], up[0]], [side[1], up[1]]])

    @property
    def gesture(self):
        fingers = self.extended()
        if not any(fingers):
            return "fist"
        if fingers == [True, True, False, False]:
            return "peace"
        if fingers == [True, False, False, True]:
            return "rock"
        if all(fingers):
            return "open"
        return ""


class HandSmoother:
    """Matches detections to the hands of the previous frame and filters them."""

    def __init__(self):
        self.hands = []

    def update(self, detections, t, smoothing=0.5):
        min_cutoff = 8.0 * (0.06 ** smoothing)
        free = list(self.hands)
        current = []
        for points, label, score, *world in detections:
            match = min(free, key=lambda h: np.linalg.norm(h.filter.x[0] - points[0]), default=None)
            if match is not None and np.linalg.norm(match.filter.x[0] - points[0]) < 0.3:
                free = [h for h in free if h is not match]
                flt = match.filter
                flt(points, t, min_cutoff)
            else:
                flt = OneEuro(points, t)
            current.append(Hand(flt.x.copy(), label, score, world[0] if world else None, t, flt))
        if len(current) < 2:
            held = [h for h in free if t - h.seen < HOLD]
            current += held[: 2 - len(current)]
        self.hands = current
        return list(current)


@dataclass
class Result:
    seq: int = -1
    frame: np.ndarray = None
    hands: list = field(default_factory=list)
    time: float = 0.0


class Tracker:
    """Runs MediaPipe on the newest camera frame, as fast as it can keep up."""

    def __init__(self, camera, settings):
        self.camera = camera
        self.settings = settings
        self.result = Result()
        self.ready = False
        self.error = ""
        self.ms = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self):
        try:
            # imported here because it takes a couple of seconds and the window
            # should already be up by then
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            # a buffer instead of a path: MediaPipe chokes on non-ASCII paths
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                self.ready = True
                self._loop(mp, landmarker)
        except Exception as e:
            self.error = f"Hand tracking failed: {e}"
            self.ready = False

    def _loop(self, mp, landmarker):
        smoother = HandSmoother()
        seq = 0
        last_ts = 0
        while not self._stop.is_set():
            new_seq, frame = self.camera.wait_newer(seq)
            if new_seq == seq or frame is None:
                continue
            seq = new_seq
            start = time.perf_counter()

            h, w = frame.shape[:2]
            small = frame
            if w > TRACK_WIDTH:
                small = cv2.resize(frame, (TRACK_WIDTH, round(h * TRACK_WIDTH / w)))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            last_ts = max(last_ts + 1, int(start * 1000))
            found = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ts
            )

            scale = np.array([w / h, 1.0])
            detections = []
            for marks, side, world in zip(
                found.hand_landmarks, found.handedness, found.hand_world_landmarks
            ):
                points = np.array([(p.x, p.y) for p in marks]) * scale
                label = side[0].category_name
                if self.camera.mirror:
                    label = {"Left": "Right", "Right": "Left"}.get(label, label)
                world = np.array([(p.x, p.y, p.z) for p in world])
                detections.append((points, label, side[0].score, world))

            hands = smoother.update(detections, start, self.settings.smoothing)
            now = time.perf_counter()
            self.result = Result(seq, frame, hands, now)
            self.ms += ((now - start) * 1000 - self.ms) * 0.1
