"""Real MediaPipe on real hand photos (tests/data, MediaPipe's public test images).

No camera needed. Covers: landmarker -> classifier on real landmarks, the ROI
search on a far (small) hand, and the whole Engine on a generated video file.
"""
import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from gesturecontrol import config
from gesturecontrol.app import Engine, resource
from gesturecontrol.classifier import FIST, POINT, THUMB_UP, VICTORY, observe
from gesturecontrol.vision import HandTracker, RoiPicker

DATA = Path(__file__).parent / "data"
MODEL = resource("models/hand_landmarker.task")


def detect(img, roi=None):
    tr = HandTracker(MODEL)          # fresh tracker: no state carried between photos
    h, w = img.shape[:2]
    try:
        return tr.process(img, roi or (0, 0, w, h), 1.0, "any")
    finally:
        tr.close()


@pytest.mark.parametrize("name,pose", [
    ("fist", FIST), ("thumb_up", THUMB_UP), ("victory", VICTORY), ("pointing_up", POINT),
    ("tasks_thumbs_up", THUMB_UP), ("tasks_victory", VICTORY), ("tasks_pointing_up", POINT),
])
def test_photo_pose(name, pose):
    img = cv2.flip(cv2.imread(str(DATA / f"{name}.jpg")), 1)       # the app mirrors frames
    res = detect(img)
    assert res is not None
    o = observe(res[0], res[1], img.shape[1], img.shape[0])
    assert o.pose == pose


def test_palm_facing_on_real_photo():
    img = cv2.flip(cv2.imread(str(DATA / "tasks_victory.jpg")), 1)  # palm towards the camera
    pts, hand = detect(img)
    o = observe(pts, hand, img.shape[1], img.shape[0])
    assert hand == "right" and o.palm


def far_scene(scale):
    """The fist photo shrunk and pasted in a 1280x720 frame, like a hand at ~1.5 m."""
    src = cv2.imread(str(DATA / "fist.jpg"))
    small = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.full((720, 1280, 3), 128, np.uint8)
    frame[120:120 + small.shape[0], 820:820 + small.shape[1]] = small
    return frame


def test_roi_search_finds_far_hand():
    frame = far_scene(0.33)                                          # hand ~45 px wide
    picker = RoiPicker()
    roi = picker.search(1280, 720, config.DEFAULTS["zone"], motion_xy=(0.72, 0.25))
    res = detect(frame, roi)
    assert res is not None, "tile search should see the small hand"
    pts = np.array(res[0])
    assert 800 < pts[:, 0].mean() < 960 and 120 < pts[:, 1].mean() < 260
    full = detect(frame)
    print("full-frame detection of the far hand:", "found" if full else "missed")


def test_engine_on_video(tmp_path):
    path = str(tmp_path / "clip.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12, (1280, 720))
    for i in range(36):                                              # fist drifting sideways
        vw.write(np.roll(far_scene(0.5), i * 8, axis=1))
    vw.release()
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["dry_run"] = True
    eng = Engine(cfg, video=path)
    eng.start()
    eng.join(30)
    assert not eng.is_alive()
    assert eng.frames >= 30
    assert eng.status["mode"] == "ready"                             # a fist alone never arms


def test_engine_feeds_the_wizard_instead_of_running_gestures(tmp_path):
    path = str(tmp_path / "clip.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12, (1280, 720))
    for i in range(24):
        vw.write(np.roll(far_scene(0.5), i * 4, axis=1))
    vw.release()
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["dry_run"] = True
    eng = Engine(cfg, video=path)
    got = []
    eng.capture, eng.capture_faces = got.append, True               # wizard mode, enrollment on
    eng.start()
    eng.join(30)
    assert len(got) >= 20 and all({"t", "hands", "faces", "sig"} <= set(f) for f in got)
    assert sum(bool(f["hands"]) for f in got) >= 15                  # real landmarks reach the wizard
    assert all(f["faces"] == [] for f in got)                        # no face in this clip
    assert eng.machine.mode == "ready"                               # no gesture logic ran
