"""Camera, cheap motion gate, ROI selection and the MediaPipe hand landmarker.

Frames live only in memory: nothing is written to disk or sent anywhere.
"""
import logging
import math

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .classifier import true_hand

log = logging.getLogger("gc.vision")


class Camera:
    def __init__(self, index, width, height):
        self.index, self.width, self.height = index, width, height
        self.cap = None
        self.fails = 0

    def open(self):
        self.release()
        if isinstance(self.index, str):                  # --video for tests
            backends = [cv2.CAP_ANY]
        else:
            # Media Foundation negotiates MJPG: 720p at 30 fps on this laptop's
            # USB2 webcam. DirectShow only got YUY2 there, capped at 8 fps.
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW]
        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            ok, frame = cap.read()
            if not ok or frame is None:
                # opened but no frames: another app holds the camera. Retry later
                # rather than falling back to DirectShow, which then limps along.
                cap.release()
                return False
            self.cap, self.fails = cap, 0
            log.info("camera %s open (%s): %dx%d", self.index, cap.getBackendName(), frame.shape[1], frame.shape[0])
            return True
        return False

    def read(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.fails += 1
            return None
        self.fails = 0
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class MotionGate:
    """Frame differencing on a 160x120 grey thumbnail; MediaPipe runs only on motion."""

    def __init__(self):
        self.prev = None

    def __call__(self, frame, zone, threshold):
        small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA),
                                              cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev, self.prev = self.prev, small
        if prev is None:
            return True, None
        x0, y0, x1, y1 = (int(zone[0] * 160), int(zone[1] * 120), int(zone[2] * 160), int(zone[3] * 120))
        mask = cv2.threshold(cv2.absdiff(small, prev)[y0:y1, x0:x1], 25, 255, cv2.THRESH_BINARY)[1]
        m = cv2.moments(mask, binaryImage=True)
        area = max((x1 - x0) * (y1 - y0), 1)
        if m["m00"] / area < threshold:
            return False, None
        return True, ((x0 + m["m10"] / m["m00"]) / 160, (y0 + m["m01"] / m["m00"]) / 120)


class RoiPicker:
    """Square crop handed to MediaPipe. At 1.5 m a hand is ~60 px in a 1280 px
    frame; the palm detector downsizes its input to 192 px, so the full frame
    would leave the hand ~9 px. A crop around the hand (or a tile of the valid
    zone while searching) keeps it large enough to detect."""

    def __init__(self):
        self.roi = None
        self.tile = 0

    def search(self, w, h, zone, motion_xy):
        zx0, zy0, zx1, zy1 = zone[0] * w, zone[1] * h, zone[2] * w, zone[3] * h
        side = int(min(max(zy1 - zy0, 360), h))
        n = max(1, math.ceil((zx1 - zx0) / (side * 0.8)))
        if motion_xy is not None:
            k = min(max(int((motion_xy[0] * w - zx0) / max(zx1 - zx0, 1) * n), 0), n - 1)
        else:
            self.tile = (self.tile + 1) % n
            k = self.tile
        cx = zx0 + (k + 0.5) * (zx1 - zx0) / n
        cy = (zy0 + zy1) / 2
        self.roi = self._clamp(cx, cy, side, w, h)
        return self.roi

    def follow(self, w, h, cx, cy, hand_px, grow=1.0):
        """Keep the crop still while the hand stays in its middle half (VIDEO-mode
        tracking needs a stable frame); re-centre when it drifts out.
        grow > 1 after a missed frame: a wider crop around the predicted spot."""
        side = int(min(max(hand_px * 7 * grow, 320), h))
        r = self.roi
        if r is not None and abs(r[2] - r[0] - side) < side * 0.35:
            mx, my = (r[2] - r[0]) / 4, (r[3] - r[1]) / 4
            if r[0] + mx < cx < r[2] - mx and r[1] + my < cy < r[3] - my:
                return r
        self.roi = self._clamp(cx, cy, side, w, h)
        return self.roi

    @staticmethod
    def _clamp(cx, cy, side, w, h):
        x0 = int(min(max(cx - side / 2, 0), w - side))
        y0 = int(min(max(cy - side / 2, 0), h - side))
        return x0, y0, x0 + side, y0 + side


class HandTracker:
    def __init__(self, model_path):
        with open(model_path, "rb") as f:
            buf = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=buf),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.last_ms = 0

    def candidates(self, frame_bgr, roi, t, want="right"):
        """All wanted hands in the crop: [(landmarks in full-frame px, real hand)].
        (No low-light boost: CLAHE / gain / gamma on darkened hand photos all
        lowered detection, 8/8 -> 5-7/8; MediaPipe already normalizes.)"""
        x0, y0, x1, y1 = roi
        crop = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ms = max(int(t * 1000), self.last_ms + 1)   # VIDEO mode needs rising timestamps
        self.last_ms = ms
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), ms)
        cw, ch = x1 - x0, y1 - y0
        out = []
        for pts, hd in zip(res.hand_landmarks, res.handedness):
            hand = true_hand(hd[0].category_name)
            if want in ("any", hand):
                out.append(([(x0 + p.x * cw, y0 + p.y * ch) for p in pts], hand))
        return out

    def process(self, frame_bgr, roi, t, want="right"):
        """Returns (landmarks in full-frame px, real hand) for the wanted hand, or None."""
        found = self.candidates(frame_bgr, roi, t, want)
        return found[0] if found else None

    def close(self):
        self.lm.close()
