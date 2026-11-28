"""Camera setup: orientation from a raised right hand, then the 9-point calibration.

The engine keeps the camera; while this window is open it hands every frame's hands
to feed() and runs no gestures. Only numbers are kept (rotation, mirror flag, the 3x3
homography and its error) in the camera's camera.json.
"""
import collections
import logging
import math
import time
import tkinter as tk
from datetime import date

import numpy as np
from PIL import Image, ImageTk

from . import screen
from . import theme as T
from .classifier import anchor, hand_size
from .overlay import target_image
from .wizard import beep, fa

log = logging.getLogger("gc.camsetup")

ORIENT_S = 2.5          # each of the two looks at the raised right hand
STEADY_S = 1.0          # hold still this long on a target
STEADY_TOL = 0.012      # frame fraction the palm may wander while "still"
TARGET_TIMEOUT_S = 20.0


def finger_angle(lm):
    """Clockwise angle (degrees) of wrist -> middle knuckle, 0 = fingers up in the image."""
    vx, vy = lm[9][0] - lm[0][0], lm[9][1] - lm[0][1]
    return math.degrees(math.atan2(vx, -vy)) % 360


def rotation_fix(samples, mirror):
    """Extra clockwise rotation (0/90/180/270) that makes a raised hand point up.

    The engine rotates first and then mirrors (unless the profile's mirror flag
    cancels that), and a horizontal flip turns a clockwise angle into an
    anticlockwise one, hence the sign. None when there were too few samples."""
    ks = [round(finger_angle(lm) / 90) % 4 for lm, _ in samples]
    if len(ks) < 6:
        return None
    k = collections.Counter(ks).most_common(1)[0][0]
    return (k * 90 if not mirror else -k * 90) % 360


def mirror_fix(samples, want="right"):
    """True when the raised right hand is seen as a left one: the picture is mirrored."""
    hands = [h for _, h in samples]
    if len(hands) < 6:
        return None
    return hands.count(want) < len(hands) / 2


def steady_point(points, tol=STEADY_TOL):
    """Median palm position if the recent points stay within tol of it, else None."""
    if len(points) < 4:
        return None
    a = np.asarray(points)
    med = np.median(a, axis=0)
    if np.abs(a - med).max() > tol:
        return None
    return float(med[0]), float(med[1])


def calib_problem(src, dst, mons):
    """Why these points can't make a usable mapping (English), or "" when they can."""
    xs, ys = [p[0] for p in src], [p[1] for p in src]
    if max(xs) - min(xs) < 0.08 or max(ys) - min(ys) < 0.06:
        return ("Your hand barely moved between the points. For each circle, move your whole hand (like moving a mouse "
                "in the air), not just the direction of your finger.")
    rms, _ = screen.reprojection_px(screen.fit_affine(src, dst), src, dst)
    l, t, r, b = screen.union(mons)
    if rms > 0.12 * math.hypot(r - l, b - t):
        return "The hand positions did not fit together (you may have shifted between points)."
    return ""


class CameraSetup:
    W, H = 760, 620

    def __init__(self, root, cfg, engine, on_done, orient=True, calib=True):
        self.cfg, self.engine, self.on_done = cfg, engine, on_done
        self.samples = collections.deque(maxlen=400)    # (t, landmarks, hand, w, h) from the engine thread
        self.steps = (["orient1", "orient2"] if orient else []) + (["calib"] if calib else [])
        self.step = None
        self.ok = False
        w = self.win = tk.Toplevel(root)
        w.title("GestureControl - Camera setup")
        w.configure(bg=T.PAPER)
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        w.geometry(f"{self.W}x{self.H}+{(sw - self.W) // 2}+{max((sh - self.H) // 2 - 40, 0)}")
        w.attributes("-topmost", True)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.title = tk.Label(w, text="", font=T.font(20, True), bg=T.PAPER, fg=T.INK)
        self.title.pack(anchor="w", padx=24, pady=(16, 0))
        self.how = tk.Label(w, text="", font=T.font(12), bg=T.PAPER, fg=T.MUTED, justify="left")
        self.how.pack(anchor="w", padx=24)
        self.cam = tk.Label(w, bg="black")
        self.cam.pack(pady=8)
        self.big = tk.Label(w, text="", font=T.font(16, True), bg=T.PAPER, fg=T.INK, justify="left")
        self.big.pack(anchor="w", padx=24)
        row = tk.Frame(w, bg=T.PAPER)
        row.pack(fill="x", padx=24, pady=12, side="bottom")
        self.main_btn = tk.Button(row, text=T.rtl("Start"), width=14, font=T.font(12, True), relief="flat",
                                  bg=T.INK, fg="white", command=self.main_action)
        self.main_btn.pack(side="left", padx=4)
        self.alt_btn = tk.Button(row, text="", width=16, font=T.font(11), relief="flat", command=self.alt_action)
        self.alt_btn.pack(side="left", padx=4)
        tk.Button(row, text=T.rtl("Cancel"), width=10, font=T.font(11), relief="flat",
                  command=self.close).pack(side="right", padx=4)
        engine.capture_hand = "any"            # a wrongly mirrored right hand must not be filtered out
        engine.capture = self.feed
        engine.calibrating = True
        self._next_step()
        self.win.after(50, self.tick)

    # ---- engine thread ---------------------------------------------------------------
    def feed(self, fr):
        if fr["hands"]:
            lm, hand = max(fr["hands"], key=lambda c: hand_size(c[0]))
            self.samples.append((fr["t"], lm, hand, fr["w"], fr["h"]))

    # ---- flow --------------------------------------------------------------------------
    def _set(self, title, how, big="", main=None, alt=None):
        self.title.config(text=T.rtl(title))
        self.how.config(text=T.wrap(how, T.font(12), 700))
        self.big.config(text=T.rtl(big))
        self.main_btn.config(text=T.rtl(main or ""), state="normal" if main else "disabled")
        if alt:
            self.alt_btn.config(text=T.rtl(alt), state="normal")
        else:
            self.alt_btn.config(text="", state="disabled")

    def _next_step(self):
        if not self.steps:
            self.ok = True
            self.close()
            return
        self.step = self.steps.pop(0)
        self.phase = "intro"
        if self.step == "orient1":
            self._set("Camera orientation", "Stand facing the camera, raise your right hand and hold your palm toward the camera "
                      "(fingers pointing at the ceiling). Press \"Start\" when you are ready.", main="Start")
        elif self.step == "orient2":
            self._start_capture()                     # second look, on the corrected picture: which hand
        else:
            self.mons = self.engine.mons or screen.monitors()
            self.targets = screen.calib_targets(self.mons)
            self.got = []                              # (camera point, screen point)
            self._set("9-point calibration", "Nine circles are shown one by one across your screens. "
                      "For each circle, move your whole hand in front of it (like moving a mouse in the air, not just "
                      "pointing a finger) and hold still for about a second until the circle fills. "
                      "Stay at the distance where you usually sit or stand.", main="Start")

    def main_action(self):
        if self.phase == "intro" and self.step == "orient1":
            self._start_capture()
        elif self.phase == "intro" and self.step == "calib":
            self.i, self.phase, self.prog, self.t_target = 0, "target", 0.0, time.monotonic()
            self._show_target()
        elif self.phase == "result":
            self._next_step()

    def alt_action(self):
        if self.phase == "result":                    # redo this step
            if self.step == "orient2":
                self.steps.insert(0, "orient2")
                self.step = "orient1"
            self.steps.insert(0, self.step)
            self._next_step()
        elif self.phase == "target":                  # skip this target
            self._advance(None)

    def _start_capture(self):
        self.samples.clear()
        self.phase, self.t0 = "orient", time.monotonic()
        beep("beep_start")
        self._set("Camera orientation", "Right hand up, palm toward the camera; hold still…", "")

    def tick(self):
        if self.win is None:
            return
        t = time.monotonic()
        frame = self.engine.preview
        if frame is not None:
            img = Image.fromarray(frame)
            img.thumbnail((480, 270))
            self._photo = ImageTk.PhotoImage(img)
            self.cam.config(image=self._photo)
        if self.phase == "orient":
            self.big.config(text=T.rtl(f"{fa(max(0, math.ceil(ORIENT_S - (t - self.t0))))} s"))
            if t - self.t0 >= ORIENT_S:
                self._orient_done()
        elif self.phase == "target":
            self._target_tick(t)
        self.win.after(50, self.tick)

    def _orient_done(self):
        smp = [(lm, hand) for _, lm, hand, _, _ in self.samples]
        cam = self.engine.camera
        if self.step == "orient1":
            fix = rotation_fix(smp, cam.get("mirror", False))
            if fix is None:
                self.phase = "result"
                self.steps.insert(0, "orient2")
                self._set("No hand detected", "Hold your right hand higher and facing the camera, then try again.", alt="Retry")
                return
            cam["rotate"] = (cam.get("rotate", 0) + fix) % 360
            log.info("orientation: rotate %+d -> %d", fix, cam["rotate"])
            self._next_step()                          # orient2 looks again on the turned picture
            return
        flip = mirror_fix(smp)
        if flip is None:
            self.phase = "result"
            self._set("No hand detected", "Hold your right hand facing the camera, then try again.", alt="Retry")
            return
        if flip:
            cam["mirror"] = not cam.get("mirror", False)
        log.info("orientation: mirror flipped=%s -> %s", flip, cam.get("mirror", False))
        self.engine.save_camera()
        self.phase = "result"
        self._set("Camera orientation set",
                  "If the pointer later moves the wrong way, change rotation and mirror by hand in the tray menu > Camera.",
                  f"Rotation: {fa(cam.get('rotate', 0))} degrees   •   Mirror: {'yes' if cam.get('mirror') else 'no'}",
                  main="Continue", alt="Retry")

    # ---- 9 points ------------------------------------------------------------------------
    def _show_target(self):
        x, y = self.targets[self.i]
        i = screen.monitor_at(self.mons, x, y)
        scale = (self.mons[i]["dpi"] if i is not None else 96) / 96
        img = target_image(scale, self.prog, f"{self.i + 1}/9")
        if self.engine.overlay is not None:
            self.engine.overlay.show_target(img, x - img.width // 2, y - img.height // 2)
        self._set("9-point calibration", "Move your hand in front of the lit circle and hold still.",
                  f"Point {fa(self.i + 1)} of 9", alt="Skip this point")

    def _target_tick(self, t):
        recent = [(lm, w, h) for ts, lm, _, w, h in self.samples if t - ts <= 0.5]
        p = steady_point([(anchor(lm)[0] / w, anchor(lm)[1] / h) for lm, w, h in recent])
        before = self.prog
        self.prog = min(self.prog + 0.05 / STEADY_S, 1.0) if p else max(self.prog - 0.1, 0.0)
        if self.prog >= 1.0 and p:
            beep("beep_ready")
            self._advance(p)
        elif t - self.t_target > TARGET_TIMEOUT_S:
            self._advance(None)
        elif abs(self.prog - before) > 1e-6:
            self._show_target()

    def _advance(self, cam_pt):
        recent = sum(1 for ts, *_ in self.samples if time.monotonic() - ts <= 1.0)
        log.info("calibration target %d/9 at %s: %s (hand seen in %d frames of the last second)", self.i + 1,
                 self.targets[self.i], "ok" if cam_pt else "skipped/timeout", recent)
        if cam_pt is not None:
            self.got.append((cam_pt, self.targets[self.i]))
        self.i += 1
        self.prog, self.t_target = 0.0, time.monotonic()
        if self.i < len(self.targets):
            self._show_target()
            return
        if self.engine.overlay is not None:
            self.engine.overlay.hide_target()
        self._calib_done()

    def _calib_done(self):
        self.phase = "result"
        if len(self.got) < 6:
            self._set("Calibration incomplete", f"Only {fa(len(self.got))} points were recorded (at least 6 needed). Try again.",
                      alt="Retry")
            return
        src, dst = [g[0] for g in self.got], [g[1] for g in self.got]
        log.info("calibration points (camera -> screen): %s", [(round(a, 3), round(b, 3), d) for (a, b), d in
                                                                  zip(src, dst)])
        bad = calib_problem(src, dst, self.mons)
        if bad:
            log.warning("9-point calibration rejected: %s", bad)
            self._set("Calibration rejected", bad + " The previous calibration was not changed.", alt="Retry")
            return
        h = screen.fit_affine(src, dst)
        rms, worst = screen.reprojection_px(h, src, dst)
        cam = self.engine.camera
        cam.update(homography=h, calib_rms_px=round(rms, 1), calib_max_px=round(worst, 1), calib_points=len(src),
                   calib_layout=screen.layout_json(self.mons), calib_date=date.today().isoformat())
        self.engine.save_camera()
        self.engine.cfg["mapping"]["mode"] = "absolute"
        self.engine.build_mapper()
        log.info("9-point calibration: %d points, rms %.1f px, max %.1f px", len(src), rms, worst)
        self._set("Calibration saved", "From now on the hand pointer lands where you point.",
                  f"Mean error {fa(round(rms))} px  •  max {fa(round(worst))} px  •  "
                  f"{fa(len(src))} points", main="Finish", alt="Retry")

    def close(self):
        if self.win is None:
            return
        log.info("camera setup closed: step=%s phase=%s ok=%s", self.step, getattr(self, "phase", None), self.ok)
        if self.engine.overlay is not None:
            self.engine.overlay.hide_target()
        self.engine.capture = None
        self.engine.capture_hand = None
        self.engine.calibrating = False
        self.engine.preview = None
        self.win.destroy()
        self.win = None
        self.on_done(self.ok)
