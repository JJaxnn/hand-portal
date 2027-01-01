"""Sends frames to the virtual camera that comes with OBS Studio.

The OBS driver reads from a block of shared memory: a header, then three NV12
frames that get used in turn. OBS itself doesn't have to be running.
"""

import ctypes
import mmap
import struct
import threading
import time
import winreg

import cv2
import numpy as np

SIZE = (1280, 720)
FPS = 30
NAME = "OBSVirtualCamVideo"
DEVICE = "OBS Virtual Camera"
CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"

HEADER = struct.Struct("<3I3I3I4xQ32x")
READ_INDEX, STATE = 4, 8
STARTING, READY, STOPPING = 1, 2, 3
FRAME_HEADER = 32


def installed():
    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Classes\CLSID\{CLSID}"))
        return True
    except OSError:
        return False


def in_use():
    """True when OBS (or something else) is already sending."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenFileMappingW.restype = ctypes.c_void_p
    handle = kernel.OpenFileMappingW(4, False, NAME)
    if handle:
        kernel.CloseHandle(ctypes.c_void_p(handle))
    return bool(handle)


def align(n):
    return (n + 31) & ~31


def to_nv12(rgb):
    h, w = rgb.shape[:2]
    planar = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).reshape(-1)
    luma, quarter = w * h, w * h // 4
    out = np.empty(luma * 3 // 2, "u1")
    out[:luma] = planar[:luma]
    out[luma::2] = planar[luma : luma + quarter]
    out[luma + 1 :: 2] = planar[luma + quarter :]
    return out


class VirtualCamera:
    def __init__(self):
        self.active = False
        self.error = ""
        self._memory = None
        self._cond = threading.Condition()
        self._pending = None
        self._thread = None
        self._next = 0.0

    def start(self):
        self.error = ""
        if not installed():
            self.error = "Needs the OBS virtual camera. Install OBS Studio (free), then try again."
        elif in_use():
            self.error = "The OBS virtual camera is busy. Stop it in OBS first."
        if self.error:
            return False
        w, h = SIZE
        slot = align(w * h * 3 // 2 + FRAME_HEADER)
        first = align(HEADER.size)
        self._offsets = [first + slot * i for i in range(3)]
        self._memory = mmap.mmap(-1, first + slot * 3, tagname=NAME)
        interval = 10_000_000 // FPS
        self._memory[: HEADER.size] = HEADER.pack(0, 0, STARTING, *self._offsets, 0, w, h, interval)
        self._count = 0
        self._pending = None
        self.active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def due(self):
        now = time.perf_counter()
        if not self.active or now < self._next:
            return False
        self._next = max(self._next + 1 / FPS, now - 1 / FPS)
        return True

    def send(self, rgb):
        with self._cond:
            self._pending = rgb
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending is not None or not self.active)
                if not self.active:
                    return
                rgb, self._pending = self._pending, None
            self._write(to_nv12(rgb))

    def _write(self, frame):
        self._count += 1
        memory, start = self._memory, self._offsets[self._count % 3]
        struct.pack_into("<I", memory, 0, self._count)
        struct.pack_into("<Q", memory, start, time.perf_counter_ns())
        data = start + FRAME_HEADER
        memory[data : data + len(frame)] = frame.tobytes()
        struct.pack_into("<I", memory, READ_INDEX, self._count)
        struct.pack_into("<I", memory, STATE, READY)

    def stop(self):
        if not self.active:
            return
        with self._cond:
            self.active = False
            self._cond.notify()
        self._thread.join(timeout=2)
        struct.pack_into("<I", self._memory, STATE, STOPPING)
        self._memory.close()
        self._memory = None
