import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

FPS = 30


def output_dir(kind):
    path = Path.home() / kind / "Hand Portal"
    path.mkdir(parents=True, exist_ok=True)
    return path


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H.%M.%S")


def save_snapshot(image):
    path = output_dir("Pictures") / f"{stamp()}.png"
    # imencode + write_bytes because cv2.imwrite can't handle non-ASCII paths
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    return path


def open_writer(path, size):
    # Windows' own H.264 encoder first, those files play everywhere
    for api, codec in ((cv2.CAP_MSMF, "H264"), (cv2.CAP_ANY, "mp4v")):
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*codec), FPS, size)
        if writer.isOpened():
            return writer
    return None


class Recorder:
    """Encodes on a separate thread and keeps the file at a constant frame rate."""

    def __init__(self):
        self.active = False
        self.path = None
        self.size = None
        self.error = ""
        self._queue = None
        self._thread = None

    @property
    def elapsed(self):
        return time.perf_counter() - self._start if self.active else 0.0

    def start(self, size, path=None):
        self.size = size
        self.error = ""
        self.path = path or output_dir("Videos") / f"{stamp()}.mp4"
        self._queue = queue.Queue(maxsize=8)
        self._start = time.perf_counter()
        self._sent = 0
        self._thread = threading.Thread(target=self._run, args=(self._queue,), daemon=True)
        self._thread.start()
        self.active = True

    def due(self):
        return self.active and self.elapsed * FPS >= self._sent

    def add(self, image):
        # if rendering fell behind, repeat the frame so the video keeps its timing
        target = int(self.elapsed * FPS) + 1
        try:
            self._queue.put_nowait((image, target - self._sent))
            self._sent = target
        except queue.Full:
            pass

    def stop(self):
        if not self.active:
            return
        self.active = False
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=10)

    def _run(self, frames):
        writer = open_writer(self.path, self.size)
        if writer is None:
            self.error = "No usable video encoder"
        while (item := frames.get()) is not None:
            if writer is None:
                continue
            image, repeat = item
            for _ in range(repeat):
                writer.write(image)
        if writer is not None:
            writer.release()
