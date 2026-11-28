"""Lock onto the enrolled user in a busy room.

Enrollment (wizard, 5 s): a colour histogram of the clothes just below the
user's face (HSV, 8x4x4 bins) and of the head, plus how far from the face and
how big the user's hand is relative to it. Only those numbers are kept, never
a picture.

At run time a light face detector (MediaPipe BlazeFace, ~1.4 ms) runs every
lock_every_s while a hand is in view. A hand is accepted only when it belongs
to the face whose clothes match the user: within the user's reach and closer
to the user than to anyone else. Several matching people = ambiguous = no action.
"""
import math

import cv2
import numpy as np

OFF, NOFACE, LOCKED, STRANGER, AMBIGUOUS = "off", "noface", "locked", "stranger", "ambiguous"


class FaceFinder:
    """BlazeFace short range on the full frame and on tiles of its upper part,
    so a face at 1.5 m (~90 px of 1280) is still big enough for the 128 px model."""

    def __init__(self, model_path, min_score=0.65):     # 0.5 found a "face" on a plain grey wall (0.53)
        from mediapipe.tasks.python import BaseOptions, vision
        with open(model_path, "rb") as f:
            buf = f.read()
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=buf), min_detection_confidence=min_score))

    def _run(self, rgb, x0, y0):
        import mediapipe as mp
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        return [(x0 + d.bounding_box.origin_x, y0 + d.bounding_box.origin_y,
                 x0 + d.bounding_box.origin_x + d.bounding_box.width,
                 y0 + d.bounding_box.origin_y + d.bounding_box.height, d.categories[0].score)
                for d in res.detections]

    def find(self, frame_bgr, near=None):
        """Faces as (x0, y0, x1, y1, score). near: a face box to look around first."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if near is not None:
            fw = near[2] - near[0]
            side = int(min(max(fw * 6, 320), h))
            cx, cy = (near[0] + near[2]) / 2, (near[1] + near[3]) / 2
            x0 = int(min(max(cx - side / 2, 0), w - side))
            y0 = int(min(max(cy - side / 2, 0), h - side))
            boxes = self._run(rgb[y0:y0 + side, x0:x0 + side], x0, y0)
            if boxes:
                return nms(boxes)
        boxes = self._run(rgb, 0, 0)
        side = int(min(h * 0.6, w))
        step = max(int(side * 0.75), 1)
        for x0 in range(0, max(w - side, 0) + 1, step):
            boxes += self._run(rgb[0:side, x0:x0 + side], x0, 0)
        return nms(boxes)

    def close(self):
        self.det.close()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, th=0.3):
    out = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(b, o) < th for o in out):
            out.append(b)
    return out


def torso_box(face, w, h):
    """Clothes region under the face: twice the face width, 1.6 face heights."""
    x0, y0, x1, y1 = face[:4]
    fw, fh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    box = (int(max(cx - fw, 0)), int(min(y1 + 0.3 * fh, h)), int(min(cx + fw, w)), int(min(y1 + 1.9 * fh, h)))
    return box if (box[2] - box[0]) * (box[3] - box[1]) >= 300 else None


def head_box(face, w, h):
    x0, y0, x1, y1 = face[:4]
    fw, fh = x1 - x0, y1 - y0
    return int(max(x0 - 0.2 * fw, 0)), int(max(y0 - 0.4 * fh, 0)), int(min(x1 + 0.2 * fw, w)), int(min(y1, h))


def _hist(frame, box):
    """Hue x saturation only (8x4). Brightness (V) is left out: the same shirt in
    morning and afternoon light moved V enough to read as a stranger."""
    x0, y0, x1, y1 = box
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hst = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
    return hst / max(hst.sum(), 1e-6)


def _drop_v(hst):
    """An 8x4x4 histogram from an older profile -> the 8x4 one used now."""
    if hst is not None and len(hst) == 128:
        return np.array(hst).reshape(8, 4, 4).sum(axis=2).ravel().tolist()
    return hst


def signature(frame, face):
    """{'torso': hist | None, 'head': hist} of one face in a frame."""
    h, w = frame.shape[:2]
    tb = torso_box(face, w, h)
    return {"torso": _hist(frame, tb) if tb else None, "head": _hist(frame, head_box(face, w, h))}


def hist_dist(a, b):
    return float(cv2.compareHist(np.float32(a), np.float32(b), cv2.HISTCMP_BHATTACHARYYA))


def enroll(samples, hand_stats=None):
    """samples: [signature(...)] of the user's face over ~5 s.
    hand_stats: [(hand-face distance / face width, hand size / face width)]."""
    torso = [s["torso"] for s in samples if s["torso"] is not None]
    head = [s["head"] for s in samples]
    if len(head) < 5:
        raise ValueError("face not seen long enough")
    prof = {"torso": np.mean(torso, 0).tolist() if len(torso) >= 5 else None, "head": np.mean(head, 0).tolist()}
    key = "torso" if prof["torso"] is not None else "head"
    spread = [hist_dist(prof[key], s[key]) for s in samples if s[key] is not None]
    prof["key"] = key
    prof["match"] = float(min(max(np.quantile(spread, 0.95) * 2.5, 0.25), 0.55))
    prof["reach"], prof["ratio"] = 6.0, [0.15, 3.0]
    add_hand_stats(prof, hand_stats)
    return prof


def add_hand_stats(prof, hand_stats):
    """Reach and hand/face size ratio from the user's own wizard frames."""
    if hand_stats and len(hand_stats) >= 10:
        d = np.array(hand_stats)
        prof["reach"] = float(min(max(np.quantile(d[:, 0], 0.99) * 1.3, 3.0), 9.0))
        prof["ratio"] = [float(np.quantile(d[:, 1], 0.01) / 1.6), float(np.quantile(d[:, 1], 0.99) * 1.6)]
    return prof


def hand_face(anchor, size_px, face):
    """(distance hand-face, hand size), both in face widths."""
    fw = max(face[2] - face[0], 1.0)
    cx, cy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
    return math.hypot(anchor[0] - cx, anchor[1] - cy) / fw, size_px / fw


class UserLock:
    def __init__(self, profile=None):
        self.set_profile(profile)
        self.faces = []
        self.last_check = -1e9

    def set_profile(self, prof):
        if prof is not None:            # old profiles keep working, no re-enrollment
            prof["torso"], prof["head"] = _drop_v(prof.get("torso")), _drop_v(prof["head"])
        self.profile = prof             # dict from enroll() or None
        self.state = OFF if prof is None else NOFACE
        self.user_face, self.user_seen, self.message = None, -1e9, ""

    def score(self, frame, face):
        """Histogram distance of a face's clothes (or head) to the user's; 0 = same."""
        sig = signature(frame, face)
        key = self.profile["key"]
        if key == "torso" and sig["torso"] is None:
            return hist_dist(self.profile["head"], sig["head"]) + 0.1   # clothes out of view: weaker
        return hist_dist(self.profile[key], sig[key])

    def update(self, t, frame, faces):
        """New face detections -> lock state."""
        self.last_check, self.faces = t, faces
        if self.profile is None:
            self.state = OFF
            return self.state
        if not faces:
            self.state, self.message = NOFACE, ""
            if t - self.user_seen > 3.0:
                self.user_face = None
            return self.state
        th = self.profile["match"]
        scored = []
        for f in faces:
            s = self.score(frame, f)
            if self.user_face is not None and t - self.user_seen < 3.0 and iou(f, self.user_face) > 0.3:
                s -= 0.08                               # where the locked user was a moment ago
            scored.append((s, f))
        scored.sort(key=lambda x: x[0])
        best = scored[0]
        if best[0] > th:
            self.state, self.message = STRANGER, "User not recognized"
        elif len(scored) > 1 and scored[1][0] <= th and scored[1][0] - best[0] < 0.06:
            self.state, self.message = AMBIGUOUS, "Several people look alike; no action will run"
        else:
            self.state, self.message = LOCKED, ""
            self.user_face, self.user_seen = best[1], t
            if self.profile["key"] == "torso" and best[0] < th * 0.6:      # follow slow light changes
                sig = signature(frame, best[1])
                if sig["torso"] is not None:
                    self.profile["torso"] = (0.98 * np.array(self.profile["torso"]) + 0.02 * sig["torso"]).tolist()
        return self.state

    def blocks(self):
        """True when no hand may act right now."""
        return self.state in (STRANGER, AMBIGUOUS)

    def accept(self, anchor, size_px):
        """Does a hand (palm anchor px, hand size px) belong to the locked user?"""
        if self.state in (OFF, NOFACE):
            return True                                 # nobody to compare with
        if self.state != LOCKED or self.user_face is None:
            return False
        d, ratio = hand_face(anchor, size_px, self.user_face)
        lo, hi = self.profile["ratio"]
        if d > self.profile["reach"] or not lo <= ratio <= hi:
            return False
        return all(hand_face(anchor, size_px, f)[0] >= d for f in self.faces if iou(f, self.user_face) < 0.3)
