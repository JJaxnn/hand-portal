import threading
import time

import cv2
from cv2_enumerate_cameras import enumerate_cameras

VIRTUAL = ("virtual", "obs", "streamfog", "snap camera", "manycam", "xsplit")


def list_cameras():
    """[(name, index)] for everything DirectShow knows about."""
    return [(c.name, c.index % 100) for c in enumerate_cameras(cv2.CAP_DSHOW)]


def pick_default(cameras):
    """First real camera, so a fresh install doesn't open on OBS."""
    for name, _ in cameras:
        if not any(v in name.lower() for v in VIRTUAL):
            return name
    return cameras[0][0] if cameras else ""


class Camera:
    """Grabs frames on its own thread and only ever keeps the newest one."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._thread = None
        self._stop = threading.Event()
        self.mirror = True
        self.status = "No camera selected"
        self.fps = 0.0

    def open(self, name, size, video=None):
        self.close()
        self._stop = threading.Event()
        self.status = "Opening camera..."
        self._thread = threading.Thread(
            target=self._run, args=(self._stop, name, size, video), daemon=True
        )
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            # some drivers take ages to hand over a frame, don't hang the UI on them
            self._thread.join(timeout=2)
            self._thread = None

    def latest(self):
        with self._cond:
            return self._seq, self._frame

    def wait_newer(self, seq, timeout=0.25):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != seq, timeout)
            return self._seq, self._frame

    def _publish(self, frame):
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def _open_device(self, name, size):
        index = dict(reversed(list_cameras())).get(name)
        if index is None:
            return None
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return None
        # without MJPG most USB cameras drop to 5-10 fps at 720p
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self, stop, name, size, video):
        while not stop.is_set():
            cap = cv2.VideoCapture(video) if video else self._open_device(name, size)
            if cap is None or not cap.isOpened():
                self.status = f"Can't open {video or name or 'camera'}. Is another app using it?"
                stop.wait(2)
                continue
            try:
                self._read_loop(stop, cap, video)
            finally:
                cap.release()
            if not stop.is_set() and not video:
                self.status = "Camera stopped sending frames, retrying..."
                stop.wait(1)

    def _read_loop(self, stop, cap, video):
        interval = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30) if video else 0
        last = time.perf_counter()
        misses = 0
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                if video:
                    return
                misses += 1
                if misses > 30:
                    return
                time.sleep(0.01)
                continue
            misses = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            if stop.is_set():
                return
            self._publish(frame)
            self.status = ""

            if interval:
                time.sleep(max(0.0, last + interval - time.perf_counter()))
            now = time.perf_counter()
            self.fps += (1 / max(now - last, 1e-4) - self.fps) * 0.1
            last = now
