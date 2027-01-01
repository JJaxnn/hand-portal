import cv2
import numpy as np
import pytest

from handportal import virtualcam
from handportal.virtualcam import HEADER, VirtualCamera, to_nv12


def test_nv12_keeps_the_colors():
    rgb = np.zeros((64, 96, 3), "u1")
    rgb[:32] = (200, 40, 60)
    rgb[32:] = (30, 90, 210)
    nv12 = to_nv12(rgb)
    assert nv12.size == 64 * 96 * 3 // 2
    back = cv2.cvtColor(nv12.reshape(96, 96), cv2.COLOR_YUV2RGB_NV12)
    assert np.abs(back.astype(int) - rgb).max() <= 4


def test_header_matches_the_driver():
    assert HEADER.size == 80


def test_explains_a_missing_driver(monkeypatch):
    monkeypatch.setattr(virtualcam, "installed", lambda: False)
    camera = VirtualCamera()
    assert not camera.start()
    assert "OBS" in camera.error


def test_frames_land_in_shared_memory(monkeypatch):
    if virtualcam.in_use():
        pytest.skip("OBS virtual camera is running")
    monkeypatch.setattr(virtualcam, "installed", lambda: True)
    camera = VirtualCamera()
    assert camera.start()
    try:
        assert virtualcam.in_use()
        assert not VirtualCamera().start()
        camera._write(np.full(1280 * 720 * 3 // 2, 77, "u1"))
        header = HEADER.unpack(camera._memory[: HEADER.size])
        assert header[:3] == (1, 1, virtualcam.READY)
        assert header[7:9] == (1280, 720)
        start = header[3 + 1] + virtualcam.FRAME_HEADER
        assert camera._memory[start] == 77
    finally:
        camera.stop()
    assert not virtualcam.in_use()
