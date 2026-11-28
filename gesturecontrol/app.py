"""Engine thread (camera -> gate -> landmarks -> classifier -> state machine ->
router -> dispatcher), global hotkey, logging and startup."""
import argparse
import copy
import ctypes
import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import psutil

from . import config, context, custom, personal, screen
from .actions import Dispatcher
from .classifier import anchor, hand_size, observe
from .context import foreground, kind, notes_editor_focused, route
from .overlay import hand_shape
from .phone import DeviceWatcher, PhoneCamera, orient
from .state_machine import ARMED, LASER, MOUSE, READY, GestureMachine, OneEuro
from .userlock import FaceFinder, UserLock, signature
from .vision import Camera, HandTracker, MotionGate, RoiPicker

log = logging.getLogger("gc")
# built-in movement gestures; one is skipped where a custom gesture already does the same thing
MOVES = {"next", "prev", "toggle_fullscreen", "minimize", "restore_min", "end_show"}
WEBCAM = ("webcam", None, "Laptop webcam")

NOTICES = {  # intent -> (popup text, seconds)
    "clear_ask": ("Give a thumbs up 👍 to clear the page (3 seconds)", 3.0),
    "clear_ok": ("Page cleared  •  Ctrl+Z to undo", 5.0),
    "clear_cancel": ("Clear cancelled", 1.5),
    "black": ("Black screen  •  fist again = back", 1.5),
    "need_arm": ("For mouse mode: open palm first until it turns green, then the pen pose", 3.0),
    "mouse_on": ("Mouse mode  •  exit: open palm", 1.5),
    "laser_on": ("Laser pointer  •  curl your finger to turn it off", 1.5),
    "scroll_on": ("Scroll  •  move your hand up or down, open your hand to stop", 2.0),
    "end_show": ("Slideshow ended", 1.5),
}
# live test mode: what each intent would have done (nothing is sent)
INTENT_FA = {"toggle_fullscreen": "Maximize window / start slideshow", "minimize": "Minimize window",
             "restore_min": "Restore window", "end_show": "End slideshow", "next": "Next slide (thumbs up)",
             "prev": "Previous slide (thumbs up)", "point_next": "Next slide (pointing)", "point_prev": "Previous slide (pointing)",
             "black": "Black screen", "clear_ask": "Clear the page?", "clear_ok": "Page would be cleared",
             "laser_on": "Laser pointer", "scroll_on": "Scroll", "mouse_on": "Mouse mode", "armed": "Armed",
             "grab_window": "Pick up window", "drop_window": "Drop window", "maximize_here": "Maximize this window",
             "close_here": "Close this window", "down": "Click", "up": "Release click"}


def resource(rel):
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return str(base / rel)


class Engine(threading.Thread):
    def __init__(self, cfg, video=None):
        super().__init__(daemon=True, name="engine")
        self.cfg = cfg
        self.video = video
        self.machine = GestureMachine(cfg)
        self.dispatcher = Dispatcher(cfg["dry_run"])
        self.notices = queue.Queue()
        self.running = True
        self.calibrating = False
        self.preview = None          # annotated frame for the calibration window only
        self.status = {"mode": "off", "progress": 0.0, "camera": "off", "error": "", "pose": None,
                       "conf": 0.0, "hand_px": 0.0, "brightness": 0.0, "fps": 0.0, "lock": "off", "lock_msg": ""}
        self.frames = 0
        self._fg_cache = (-1.0, None, "other")
        self.capture = None          # wizard callback: gets every frame's hands, no gestures run
        self.capture_faces = False   # ... with faces on every frame (user enrollment)
        self.live_test = False       # show what was recognized, send nothing
        self.lock = UserLock()
        # v3: camera source (laptop webcam or a phone over USB), each with its own profile
        self.base_th = copy.deepcopy(cfg["thresholds"])
        self.base_dirs = {k: cfg[k] for k in ("swipe_mirror", "scroll_invert")}
        self.source = self.want = WEBCAM
        self.cam_id, self.cam_name = "webcam", WEBCAM[2]
        self.camera = {}             # camera.json of the active camera
        self.zone = cfg["zone"]
        self.need_setup = None       # camera id the UI should run orientation + calibration + wizard for
        self.capture_hand = None     # "any" while the camera setup looks for the right hand
        self.watcher = None
        self.phone = {"state": "none", "hint": ""}
        self.overlay = None          # overlay.Overlay, set by main() when there is a UI
        self.mons = []
        self.mapper = None
        self.fpx = self.fpy = None
        self.arm_center = (0.5, 0.5)
        self.pointer = None          # last pointer state pushed to the overlay
        self.status.update(cam_name=self.cam_name, lat_ms=0.0, cam_fps=0.0, loop_ms=0.0)
        personal.use_camera("webcam")
        self.reload_profile()

    def reload_profile(self):
        """(Re)load the active camera's personal model, enrolled user and camera.json."""
        self.cfg["thresholds"] = copy.deepcopy(self.base_th)      # another camera's tuning must not leak in
        self.cfg.update(self.base_dirs)
        self.model = personal.load_model() if self.cfg.get("personal_model", True) else None
        if self.model is not None:
            self.cfg["thresholds"].update(self.model.thresholds)
            self.cfg.update(self.model.directions)
        self.camera = personal.load_camera()
        self.custom_names = list(custom.load(personal.PROFILE_DIR))
        self.custom = custom.Matcher(custom.load(personal.PROFILE_DIR).values())
        if self.cam_id == "webcam":
            self.zone = self.cfg["zone"]
        else:
            self.zone = self.camera.setdefault("zone", list(self.cfg.get("phone_zone", [0, 0, 1, 1])))
        self.machine.zone = self.zone
        self.build_mapper()
        th = self.cfg["thresholds"]
        self.filter = personal.PoseFilter(n=th["confirm_frames"], min_conf=th["min_conf"])
        prof = None
        if self.cfg.get("user_lock", True):
            try:
                prof = json.loads((personal.PROFILE_DIR / "user.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prof = None
        self.lock.set_profile(prof)
        log.info("profile %s: model=%s lock=%s", self.cam_id, self.model.kind if self.model else "rules",
                 prof is not None)

    def _custom_covers(self, intent, ctx):
        acts = route(intent, ctx, self.cfg)
        return bool(acts) and any(route(("custom:" + n,), ctx, self.cfg) == acts for n in self.custom_names)

    def save_camera(self):
        personal.save_camera(self.camera)

    def build_mapper(self):
        """Hand -> screen mapping for the current monitors, camera and mapping settings."""
        if not self.mons:
            return
        mp_cfg, h = self.cfg["mapping"], self.camera.get("homography")
        if h is not None and self.camera.get("calib_layout") != screen.layout_json(self.mons):
            log.warning("monitor layout changed since the 9-point calibration: using the default region")
            h = None
        m = self.cfg["mouse"]
        self.mapper = screen.Mapper(self.mons, mp_cfg.get("mode", "absolute"), mp_cfg.get("monitor"), h,
                                    mp_cfg.get("region", (0.15, 0.1, 0.85, 0.9)), m["size"], m["sensitivity"])
        self.machine.mapper = self.mapper
        self.fpx = self.fpy = None

    def reconnect(self):
        """Reopen the current camera with new settings (facing, resolution)."""
        if self.source[0] == "phone":
            self.source = None

    def _phone_changed(self, state, serial, name, hint):
        """DeviceWatcher callback (its own thread)."""
        self.phone = {"state": state, "hint": hint}
        if state == "ready":
            self.want = ("phone", serial, name)
        else:
            self.want = WEBCAM
            if hint:
                self.notify(hint, 8.0)

    def _open_source(self, want, now):
        """Switch to want = (kind, serial, name): the profile follows the camera."""
        kind_, serial, name = want
        self.source = want
        self.cam_id = "webcam" if kind_ == "webcam" else f"phone-{serial}"
        self.cam_name = name if kind_ == "webcam" else f"{name} (USB)"
        personal.use_camera(self.cam_id)
        self.reload_profile()
        self.machine.to_ready(now)
        self.status.update(cam_name=self.cam_name, lat_ms=0.0, cam_fps=0.0)
        cfg = self.cfg
        if kind_ == "webcam":
            cam = Camera(self.video or cfg["camera_index"], cfg["camera_width"], cfg["camera_height"])
        else:
            cam = PhoneCamera(serial, name, cfg)
            if not (personal.PROFILE_DIR / "model.json").exists() and not self.camera.get("setup_done"):
                self.need_setup = self.cam_id          # new camera: orientation, calibration, then training
        log.info("camera source -> %s", self.cam_id)
        self.notify(f"Camera: {self.cam_name}", 3.0)
        return cam

    def notify(self, text, secs=2.0):
        self.notices.put((text, secs))

    def context(self, t):
        """Foreground app, refreshed at most 4x per second."""
        when, hwnd, ctx = self._fg_cache
        if t - when > 0.25:
            hwnd, proc, cls, title = foreground()
            ctx = kind(proc, cls, title, self.cfg["notes_match"])
            self._fg_cache = (t, hwnd, ctx)
        return hwnd, ctx

    def stop(self):
        self.running = False

    def run(self):
        try:
            self._run()
        except Exception:
            log.exception("engine crashed")
            self.status.update(camera="error", mode="error", error="Internal error - see the log")

    def _run(self):
        cfg = self.cfg
        screen.pmv2_thread()                             # true pixels on mixed-DPI monitors (SendInput too)
        self.mons = screen.monitors()
        mons_key, mons_t = screen.layout_key(self.mons), 0.0
        log.info("monitors: %s", self.mons)
        context.load_actions(config.APP_DIR / "actions.json")
        tracker = HandTracker(resource("models/hand_landmarker.task"))
        faces = None                                     # face detector, built on first need
        cam = self._open_source(WEBCAM, time.monotonic())
        open_fails = 0
        if cfg.get("phone_camera", True) and not self.video:
            self.watcher = DeviceWatcher(self._phone_changed)
            self.watcher.start()
        gate, picker = MotionGate(), RoiPicker()
        proc = psutil.Process()
        proc.cpu_percent(None)
        last_hand_t, last_hand = -1e9, None
        vel, misses = (0.0, 0.0), 0                      # palm velocity px/s, frames lost in a row
        next_open = 0.0
        stats = {"n": 0, "mp": 0, "mp_ms": 0.0, "face": 0, "face_ms": 0.0, "rejected": 0, "loop_ms": 0.0,
                 "t0": time.monotonic()}

        while self.running:
            now = time.monotonic()
            self.dispatcher.dry_run = cfg["dry_run"]
            if self.want != self.source and not self.video:
                cam.release()
                cam = self._open_source(self.want, now)
                last_hand_t, last_hand, open_fails, next_open = -1e9, None, 0, 0.0
                self.status.update(camera="off")
            if now - mons_t > 2.0:                       # TV plugged / unplugged, layout or scaling changed
                mons_t = now
                context.reload_if_changed()
                mons = screen.monitors()
                if mons and screen.layout_key(mons) != mons_key:
                    mons_key, self.mons = screen.layout_key(mons), mons
                    log.info("monitors changed: %s", mons)
                    self.build_mapper()
                    if self.overlay is not None:
                        self.overlay.refresh_monitors(mons)
            if not cfg["enabled"]:
                if cam.cap is not None:
                    cam.release()
                    self.machine.to_ready(now)
                    log.info("disabled: camera released")
                self.status.update(mode="off", camera="off", progress=0.0)
                time.sleep(0.2)
                continue

            if cam.cap is None:
                if now < next_open:
                    time.sleep(0.2)
                    continue
                if not cam.open():
                    next_open = now + 3.0
                    open_fails += 1
                    if isinstance(cam, PhoneCamera):
                        msg = "The phone camera app is not responding - restarting it…"
                        if open_fails % 2 == 0 and self.watcher is not None:
                            self.watcher.relaunch(cam.serial)   # closed / crashed / phone was locked
                    else:
                        msg = "The camera could not be opened or another app is using it - retrying…"
                    if self.status["camera"] != "error":
                        log.warning("camera %s unavailable, retrying every 3 s", cam.index)
                        self.notify(msg, 3.0)
                    self.status.update(camera="error", error=msg, mode="error")
                    if self.video:
                        return
                    continue
                open_fails = 0
                self.status.update(camera="on", error="")

            frame = cam.read()
            if frame is None:
                if self.video:
                    log.info("video finished")
                    return
                if cam.fails > 10:
                    log.warning("camera stopped delivering frames; reopening (%s)", getattr(cam, "error", ""))
                    cam.release()
                    self.notify("Camera connection lost - retrying…", 3.0)
                    if isinstance(cam, PhoneCamera) and self.watcher is not None:
                        self.watcher.relaunch(cam.serial)
                time.sleep(0.05)
                continue

            t = time.monotonic()
            t_loop = time.perf_counter()
            rot = self.camera.get("rotate", 0)              # orientation fix of this camera (setup / tray)
            if rot:
                frame = orient(frame, rot)
            if not self.camera.get("mirror", False):        # mirror view (the fix cancels it)
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            zone = [0, 0, 1, 1] if self.machine.mode in (MOUSE, LASER) else self.zone
            moved, motion_xy = gate(frame, zone, cfg["motion_threshold"])
            recent = t - last_hand_t < 1.0

            obs = res = roi = None
            capture = self.capture
            if recent or moved or capture:
                if recent and last_hand is not None:
                    # predict where the palm is now from its last motion; after a
                    # missed frame look in a wider crop instead of giving up
                    dt = t - last_hand_t
                    px, py = last_hand[0] + vel[0] * dt, last_hand[1] + vel[1] * dt
                    roi = picker.follow(w, h, px, py, last_hand[2], grow=1.0 + 0.6 * min(misses, 2))
                else:
                    roi = picker.search(w, h, zone, motion_xy)
                t_mp = time.perf_counter()
                cands = tracker.candidates(frame, roi, t, self.capture_hand or cfg["hand"])
                stats["mp"] += 1
                stats["mp_ms"] += (time.perf_counter() - t_mp) * 1000
                lock = self.lock
                found = None
                want_faces = capture is not None and self.capture_faces
                if (lock.profile is not None or want_faces) and (cands or want_faces) and (
                        want_faces or t - lock.last_check >= cfg["lock_every_s"]):
                    if faces is None:
                        faces = FaceFinder(resource("models/blaze_face_short_range.tflite"))
                    t_f = time.perf_counter()
                    found = faces.find(frame, near=lock.user_face)
                    stats["face"] += 1
                    stats["face_ms"] += (time.perf_counter() - t_f) * 1000
                    if lock.profile is not None and capture is None:
                        lock.update(t, frame, found)
                if capture is not None:
                    big = max(found, key=lambda f: f[2] - f[0]) if found else None
                    capture({"t": t, "w": w, "h": h, "hands": cands, "faces": found,
                             "sig": signature(frame, big) if big and want_faces else None})
                    res = cands[0] if cands else None
                else:
                    if not lock.blocks():
                        res = next((c for c in cands if lock.accept(anchor(c[0]), hand_size(c[0]))), None)
                    if cands and res is None:
                        stats["rejected"] += 1
                if res is not None:
                    obs = observe(res[0], res[1], w, h, self.model)
                    pos = (obs.x * w, obs.y * h)
                    if last_hand is not None and 0 < t - last_hand_t < 0.5:
                        k = 1.0 / (t - last_hand_t)
                        vel = ((pos[0] - last_hand[0]) * k, (pos[1] - last_hand[1]) * k)
                    last_hand_t, last_hand, misses = t, (*pos, obs.size * w), 0
                else:
                    misses += 1
                    if misses > 2:
                        vel = (0.0, 0.0)
            if obs is not None:
                self.status["conf"] = obs.conf
            personal.apply_filter(self.filter, t, obs)
            self.status.update(lock=self.lock.state, lock_msg=self.lock.message if self.lock.blocks() else "")

            hwnd, ctx = self.context(t)
            intents = [] if capture is not None else self.machine.update(t, obs, ctx)
            if capture is None and self.machine.mode == ARMED:
                name = self.custom.update(t, obs.x * w if obs else None, obs.y * h if obs else None,
                                          obs.size * w if obs else None, (obs.raw or obs.pose) if obs else None)
                if name:
                    self.machine.extend(t)
                    intents.append(("custom:" + name,))
            elif self.machine.mode != ARMED:
                self.custom.reset()
            for intent in intents:
                if intent[0] in MOVES and self._custom_covers(intent, ctx):
                    log.info("gesture %s skipped: a custom gesture does this in %s", intent[0], ctx)
                    continue
                if intent[0] not in ("move", "wheel"):
                    log.info("gesture %s ctx=%s%s", intent[0], ctx, " (live test)" if self.live_test else "")
                if self.live_test:
                    if intent[0] in INTENT_FA:
                        self.notify("Detected: " + INTENT_FA[intent[0]], 1.5)
                    elif intent[0].startswith("custom:"):
                        self.notify("Detected: custom movement \"" + intent[0][7:] + "\"", 1.5)
                    continue
                if intent[0] == "clear_ok" and ctx == "notes" and not notes_editor_focused():
                    log.warning("clear skipped: focus is not inside a note editor")
                    self.notify("No note is open - nothing was cleared", 3.0)
                    continue
                if intent[0] in NOTICES:
                    self.notify(*NOTICES[intent[0]])
                self.dispatcher.run(route(intent, ctx, cfg), hwnd)

            m = self.machine
            pose = obs.pose if obs else None
            if pose != self.status["pose"]:
                log.info("pose %s mode=%s", pose, m.mode)   # what was seen, for tuning from the log
            self.status.update(mode=m.mode, progress=m.progress, pose=pose,
                               hand_px=obs.size * w if obs else 0.0)
            if self.overlay is not None:
                self._push_pointer(t, obs, res, w, capture)
            if isinstance(cam, PhoneCamera):
                self.status.update(lat_ms=cam.stat["lat_ms"], cam_fps=cam.stat["fps"])
            if self.calibrating:
                self._draw_preview(frame, roi, res, obs)
            self.frames += 1
            stats["n"] += 1
            stats["loop_ms"] += (time.perf_counter() - t_loop) * 1000
            if t - stats["t0"] >= 30:
                self._log_stats(stats, proc, t)

            if capture is not None:
                fps = 15                                 # wizard: denser recordings
            elif self.machine.mode in (MOUSE, LASER):
                fps = cfg["fps_mouse"]
            elif self.machine.mode != READY and cfg["overlay"].get("enabled", True):
                fps = cfg.get("fps_armed", 30)           # armed: the live pointer follows the hand smoothly
            elif t - last_hand_t < cfg["idle_after_s"]:
                fps = cfg["fps_active"]
            else:
                fps = cfg["fps_idle"]
            time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - now)))

        cam.release()
        if self.watcher is not None:
            self.watcher.stop()
        tracker.close()
        if faces is not None:
            faces.close()

    def _push_pointer(self, t, obs, res, w, capture):
        """Where the hand is on the screens, for the live pointer (visual only)."""
        m = self.machine
        show = capture is None and self.cfg["enabled"] and self.mapper is not None
        p = self.pointer
        if obs is not None and show:
            if m.mode == READY:
                self.arm_center = (obs.x, obs.y)       # relative mapping starts where the hand is when armed
            center = m.mouse_center if m.mode in (MOUSE, LASER) else self.arm_center
            px, py = self.mapper(obs.x, obs.y, center)
            l, tp, r, b = screen.union(self.mons)
            mc = self.cfg["mouse"]
            if self.fpx is None:
                self.fpx, self.fpy = OneEuro(mc["min_cutoff"], mc["beta"]), OneEuro(mc["min_cutoff"], mc["beta"])
            # filtered in screen fractions so beta means the same on any desktop size
            px = l + self.fpx((px - l) / max(r - l, 1), t) * (r - l)
            py = tp + self.fpy((py - tp) / max(b - tp, 1), t) * (b - tp)
            p = {"show": True, "x": round(px), "y": round(py), "mode": m.mode, "pose": obs.pose,
                 "progress": m.progress, "lm": hand_shape(res[0], anchor(res[0]), obs.size * w), "seen": t}
        elif p is not None:
            p = dict(p, show=show and t - p["seen"] < 2.0, mode=m.mode, progress=m.progress)
            if not p["show"]:
                self.fpx = None
        self.pointer = p
        if p is not None:
            self.overlay.push(p)

    def _log_stats(self, s, proc, t):
        dt = t - s["t0"]
        fps = s["n"] / dt
        self.status["fps"] = fps
        self.status["loop_ms"] = s["loop_ms"] / max(s["n"], 1)
        log.info("stats fps=%.1f mediapipe_runs=%.1f/s mediapipe_ms=%.1f face_runs=%.2f/s face_ms=%.1f "
                 "hands_rejected=%d lock=%s loop_ms=%.1f cpu=%.1f%% (of one core) mode=%s camera=%s "
                 "capture_to_frame_ms=%.0f camera_fps=%.1f overlay_ms=%.2f",
                 fps, s["mp"] / dt, s["mp_ms"] / max(s["mp"], 1), s["face"] / dt, s["face_ms"] / max(s["face"], 1),
                 s["rejected"], self.lock.state, s["loop_ms"] / max(s["n"], 1),
                 proc.cpu_percent(None), self.machine.mode, self.cam_id, self.status["lat_ms"],
                 self.status["cam_fps"], self.overlay.render_ms if self.overlay else 0.0)
        s.update(n=0, mp=0, mp_ms=0.0, face=0, face_ms=0.0, rejected=0, loop_ms=0.0, t0=t)

    def _draw_preview(self, frame, roi, res, obs):
        h, w = frame.shape[:2]
        img = frame.copy()
        x0, y0, x1, y1 = self.zone
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 200, 0), 2)
        if obs:  # the mouse region as it would be if mouse mode started here
            m = self.machine
            cx, cy = m.mouse_center if m.mode == MOUSE else (obs.x, obs.y)
            rw, rh = (v / max(self.cfg["mouse"]["sensitivity"], 0.1) for v in self.cfg["mouse"]["size"])
            cv2.rectangle(img, (int((cx - rw / 2) * w), int((cy - rh / 2) * h)),
                          (int((cx + rw / 2) * w), int((cy + rh / 2) * h)), (200, 120, 0), 1)
        if roi:
            cv2.rectangle(img, roi[:2], roi[2:], (0, 200, 255), 1)
        if res:
            for x, y in res[0]:
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)
            cv2.putText(img, f"{obs.pose} {obs.conf:.2f}  palm={obs.palm}  {self.machine.mode}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        for f in self.lock.faces or ():
            mine = self.lock.user_face is not None and f[:4] == self.lock.user_face[:4]
            cv2.rectangle(img, (int(f[0]), int(f[1])), (int(f[2]), int(f[3])),
                          (0, 220, 0) if mine else (160, 160, 160), 2)
        self.status["brightness"] = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        k = min(640 / w, 360 / h)                      # fit 640x360, keep the aspect (portrait phones)
        self.preview = cv2.cvtColor(cv2.resize(img, (int(w * k), int(h * k))), cv2.COLOR_BGR2RGB)


# ---- global hotkey ------------------------------------------------------------
MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT, WM_HOTKEY = 0x4000, 0x0312


def parse_hotkey(s):
    mods, vk = MOD_NOREPEAT, None
    for part in s.lower().replace(" ", "").split("+"):
        if part in MODS:
            mods |= MODS[part]
        elif len(part) == 1:
            vk = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit():
            vk = 0x6F + int(part[1:])
    if vk is None:
        raise ValueError(f"bad hotkey: {s}")
    return mods, vk


def hotkey_thread(specs, callback, on_result):
    """Register the first free hotkey of specs; on_result(spec or None)."""
    def loop():
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        active = None
        for spec in specs:
            try:
                mods, vk = parse_hotkey(spec)
            except ValueError:
                log.error("invalid hotkey %r", spec)
                continue
            if user32.RegisterHotKey(None, 1, mods, vk):
                active = spec
                break
            log.warning("hotkey %s is taken by another program", spec)
        on_result(active)
        if active is None:
            return
        log.info("hotkey %s registered", active)
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                callback()
    threading.Thread(target=loop, daemon=True, name="hotkey").start()


# ---- startup ------------------------------------------------------------------
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def set_autostart(on):
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if on:
            if getattr(sys, "frozen", False):
                cmd = f'"{sys.executable}"'
            else:
                main_py = Path(__file__).resolve().parent.parent / "main.py"
                cmd = f'"{Path(sys.executable).with_name("pythonw.exe")}" "{main_py}"'
            winreg.SetValueEx(k, "GestureControl", 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(k, "GestureControl")
            except FileNotFoundError:
                pass


def single_instance():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.CreateMutexW(None, False, "Local\\GestureControl.SingleInstance")
    return handle, ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


def setup_logging():
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(config.LOG_DIR / "gesturecontrol.log",
                                             maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(h)


def main(argv=None):
    for name in ("stdout", "stderr"):             # --noconsole build has no streams
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    ap = argparse.ArgumentParser(prog="GestureControl")
    ap.add_argument("--dry-run", action="store_true", help="log gestures, send no keys")
    ap.add_argument("--video", help="read frames from a video file instead of the camera")
    ap.add_argument("--seconds", type=float, help="quit after this many seconds (testing)")
    ap.add_argument("--no-ui", action="store_true", help="no tray/overlay (testing)")
    args = ap.parse_args(argv)

    setup_logging()
    _mutex, first = single_instance()
    if not first:
        log.info("already running; exiting")
        return 0
    cfg = config.load()
    if args.dry_run:
        cfg["dry_run"] = True
    log.info("start: dry_run=%s hand=%s camera=%s", cfg["dry_run"], cfg["hand"], cfg["camera_index"])

    engine = Engine(cfg, args.video)
    if not args.no_ui:
        from .overlay import Overlay
        engine.overlay = Overlay(cfg["overlay"])
        engine.overlay.start()
    engine.start()

    def toggle():
        cfg["enabled"] = not cfg["enabled"]
        log.info("toggle: enabled=%s", cfg["enabled"])
        engine.notify("GestureControl turned on" if cfg["enabled"] else "GestureControl turned off", 1.5)

    def hotkey_result(active):
        if active is None:
            engine.notify("The hotkey was not available - turn it on/off from the tray menu", 4.0)
        elif active != cfg["hotkey"]:
            engine.notify(f"{cfg['hotkey']} is used by another program; hotkey: {active}", 5.0)
        engine.hotkey = active

    engine.hotkey = cfg["hotkey"]
    hotkey_thread([cfg["hotkey"], "ctrl+alt+shift+g"], toggle, hotkey_result)

    if args.no_ui:
        end = time.monotonic() + (args.seconds or 1e9)
        while engine.is_alive() and time.monotonic() < end:
            time.sleep(0.2)
    else:
        from .ui import App
        App(cfg, engine, toggle, set_autostart, seconds=args.seconds).run()
    engine.stop()
    engine.join(3)
    log.info("exit (frames=%d)", engine.frames)
    return 0
