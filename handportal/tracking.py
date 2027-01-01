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
    seen: float = 0.0
    filter: OneEuro = field(default=None, repr=False)

    @property
    def palm(self):
        return self.points[[0, 5, 9, 13, 17]].mean(axis=0)

    @property
    def size(self):
        """Wrist to middle knuckle. Doesn't change when the fingers curl."""
        return float(np.linalg.norm(self.points[9] - self.points[0])) + 1e-6

    def extended(self):
        """Which of index, middle, ring and pinky are straight."""
        d = np.linalg.norm(self.points - self.points[WRIST], axis=1)
        return [bool(d[tip] > d[tip - 2] * 1.08) for tip in TIPS[1:]]

    @property
    def gesture(self):
        fingers = self.extended()
        if not any(fingers):
            return "fist"
        if fingers == [True, True, False, False]:
            return "peace"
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
        for points, label, score in detections:
            match = min(free, key=lambda h: np.linalg.norm(h.filter.x[0] - points[0]), default=None)
            if match is not None and np.linalg.norm(match.filter.x[0] - points[0]) < 0.3:
                free = [h for h in free if h is not match]
                flt = match.filter
                flt(points, t, min_cutoff)
            else:
                flt = OneEuro(points, t)
            current.append(Hand(flt.x.copy(), label, score, t, flt))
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
            for marks, side in zip(found.hand_landmarks, found.handedness):
                points = np.array([(p.x, p.y) for p in marks]) * scale
                label = side[0].category_name
                if self.camera.mirror:
                    label = {"Left": "Right", "Right": "Left"}.get(label, label)
                detections.append((points, label, side[0].score))

            hands = smoother.update(detections, start, self.settings.smoothing)
            now = time.perf_counter()
            self.result = Result(seq, frame, hands, now)
            self.ms += ((now - start) * 1000 - self.ms) * 0.1
