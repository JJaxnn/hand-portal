import json

import cv2
import numpy as np

from handportal import settings as config
from handportal.capture import pick_default
from handportal.recorder import Recorder


def test_default_camera_skips_virtual_ones():
    assert pick_default([("OBS Virtual Camera", 0), ("USB Webcam", 1)]) == "USB Webcam"
    assert pick_default([("OBS Virtual Camera", 0)]) == "OBS Virtual Camera"
    assert pick_default([]) == ""


def test_settings_round_trip(tmp_path):
    path = tmp_path / "deep" / "settings.json"
    s = config.Settings(hole=True, fill=4, hole_size=1.7)
    config.save(s, path)
    assert config.load(path) == s


def test_settings_survive_bad_files(tmp_path):
    path = tmp_path / "settings.json"
    assert config.load(path) == config.Settings()
    for text in ("{not json", "[1, 2]", '"hi"'):
        path.write_text(text)
        assert config.load(path) == config.Settings()
    path.write_text(json.dumps({"fill": 99, "hole": "yes", "bloom": 1, "resolution": "1x1", "old": 3}))
    s = config.load(path)
    assert (s.fill, s.hole, s.bloom, s.resolution) == (0, False, 1.0, "1280x720")


def test_recording_is_playable(tmp_path):
    path = tmp_path / "clip.mp4"
    rec = Recorder()
    rec.start((320, 240), path)
    frames = 0
    while rec.elapsed < 0.7:
        if rec.due():
            rec.add(np.full((240, 320, 3), 90, "u1"))
            frames += 1
    rec.stop()
    assert rec.error == ""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    count = 1
    while cap.read()[0]:
        count += 1
    cap.release()
    assert ok and frame.shape == (240, 320, 3)
    assert 17 <= count <= 24
