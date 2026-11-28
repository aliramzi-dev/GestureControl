"""User lock: enrollment from clothes colour, choosing the user's hand among
several people, strangers, look-alikes and re-acquiring the user. Face boxes
are given directly (the detector itself is smoke-tested on a real photo)."""
from pathlib import Path

import cv2
import numpy as np

from gesturecontrol import userlock as U
from gesturecontrol.app import resource

RED, BLUE, GREEN = (40, 40, 200), (200, 60, 30), (40, 170, 40)    # BGR shirts


def person(img, face, shirt):
    x0, y0, x1, y1 = face
    cv2.rectangle(img, (x0, y0), (x1, y1), (150, 170, 210), -1)        # skin
    fw = x1 - x0
    cv2.rectangle(img, (x0 - fw, y1 + 5), (x1 + fw, y1 + 3 * fw), shirt, -1)
    return face + (0.95,)


def scene(*people, seed=0):
    img = np.full((720, 1280, 3), 110, np.uint8)
    faces = [person(img, f, c) for f, c in people]
    noise = np.random.default_rng(seed).normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), faces


ME, OTHER = (300, 100, 380, 190), (900, 100, 980, 190)


def enrolled():
    sigs = []
    for k in range(20):
        img, faces = scene((ME, RED), seed=k)
        sigs.append(U.signature(img, faces[0]))
    return U.UserLock(U.enroll(sigs))


def test_enroll_needs_the_face():
    try:
        U.enroll([])
        raise AssertionError("should refuse")
    except ValueError:
        pass
    prof = enrolled().profile
    assert prof["key"] == "torso" and 0.25 <= prof["match"] <= 0.55 and len(prof["torso"]) == 32


def test_dimmer_light_is_still_the_user():
    lock = enrolled()
    img, faces = scene((ME, RED), (OTHER, BLUE))
    dim = (img * 0.45).astype(np.uint8)                # same room, much less light
    assert lock.update(1.0, dim, faces) == U.LOCKED and lock.user_face[:4] == ME


def test_old_three_channel_profile_still_matches():
    sigs = []
    for k in range(20):
        img, faces = scene((ME, RED), seed=k)
        x0, y0, x1, y1 = U.torso_box(faces[0], 1280, 720)
        hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        old = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        sigs.append({"torso": old / old.sum(), "head": np.full(128, 1 / 128)})
    lock = U.UserLock(U.enroll(sigs))                  # a profile saved by the old version
    img, faces = scene((ME, RED), (OTHER, BLUE))
    assert len(lock.profile["torso"]) == 32 and lock.update(1.0, img, faces) == U.LOCKED


def test_picks_the_users_hand_and_ignores_the_other_person():
    lock = enrolled()
    img, faces = scene((ME, RED), (OTHER, BLUE))
    assert lock.update(1.0, img, faces) == U.LOCKED and lock.user_face[:4] == ME
    assert lock.accept((380, 400), 40)                 # my hand, below my face
    assert not lock.accept((960, 400), 40)             # the other person's hand
    assert not lock.accept((340, 400), 400)            # far too big for my reach: someone close to the camera


def test_stranger_alone_blocks_and_look_alikes_are_ambiguous():
    lock = enrolled()
    img, faces = scene((OTHER, BLUE))
    assert lock.update(1.0, img, faces) == U.STRANGER and lock.blocks() and not lock.accept((960, 400), 40)
    img, faces = scene((ME, RED), (OTHER, RED))
    assert lock.update(2.0, img, faces) == U.AMBIGUOUS and lock.blocks()


def test_no_face_lets_hands_through_and_user_is_found_again():
    lock = enrolled()
    img, faces = scene((ME, RED), (OTHER, GREEN))
    assert lock.update(1.0, img, faces) == U.LOCKED
    blank, _ = scene()
    assert lock.update(2.0, blank, []) == U.NOFACE and lock.accept((100, 600), 40)
    moved = (500, 120, 580, 210)                       # came back somewhere else
    img, faces = scene((OTHER, GREEN), (moved, RED))
    assert lock.update(9.0, img, faces) == U.LOCKED and lock.user_face[:4] == moved


def test_continuity_breaks_a_near_tie_with_the_same_place():
    lock = enrolled()
    img, faces = scene((ME, RED))
    lock.update(1.0, img, faces)
    img, faces = scene((ME, RED), (OTHER, (45, 45, 190)))   # someone in an almost identical shirt
    assert lock.update(1.5, img, faces) == U.LOCKED and lock.user_face[:4] == ME


def test_unenrolled_lock_is_off():
    lock = U.UserLock(None)
    img, faces = scene((ME, RED))
    assert lock.update(1.0, img, faces) == U.OFF and lock.accept((0, 0), 10) and not lock.blocks()


def test_face_detector_runs_on_a_real_frame():
    finder = U.FaceFinder(resource("models/blaze_face_short_range.tflite"))
    try:
        img = cv2.imread(str(Path(__file__).parent / "data" / "victory.jpg"))
        found = finder.find(cv2.resize(img, (1280, 720)))
        assert all(len(f) == 5 for f in found)         # a hand photo: works, no crash
    finally:
        finder.close()
