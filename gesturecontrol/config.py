"""Settings: defaults + a JSON file in %APPDATA%\\GestureControl\\config.json."""
import copy
import json
import os
from pathlib import Path

APP_DIR = Path(os.environ.get("APPDATA", Path.home())) / "GestureControl"
CONFIG_PATH = APP_DIR / "config.json"
LOG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GestureControl"

CONFIG_VERSION = 3

DEFAULTS = {
    "config_version": CONFIG_VERSION,
    "enabled": True,
    "dry_run": False,
    "hand": "right",                 # right | left | any
    "camera_index": 0,
    "camera_width": 1280,
    "camera_height": 720,
    # valid zone (normalized to the mirrored frame): hands outside it are ignored.
    # A laptop webcam sits above the screen, so a raised hand shows up low in
    # the frame (the user's open palm measured y 0.56-0.88).
    "zone": [0.03, 0.0, 0.97, 0.9],
    "hotkey": "ctrl+alt+g",
    "autostart": False,
    "show_guide": True,             # open the gesture guide at start-up
    "fps_active": 12,
    "fps_idle": 5,
    "fps_mouse": 30,                 # pointer updates per second in mouse mode
    "idle_after_s": 10.0,
    "motion_threshold": 0.002,       # fraction of changed pixels in the 160x120 gate
    "gestures": {
        "fullscreen": True,
        "swipe": True,
        "black_screen": True,
        "clear_notes": True,
        "mouse": True,
        "laser": True,          # point in a slide show: laser pointer
        "scroll": True,         # victory sign + hand up/down: scroll (not in a slide show)
        "point_nav": True,      # PowerPoint: point left/right = previous/next slide (repeats while held)
        "minimize": True,       # grab (open -> fist) and pull down: minimize the window
        "restore_min": True,    # grab and lift up: bring back the window minimized last
        "end_show": True,       # in a slide show, grab and pull down = Esc (end the show)
    },
    "personal_model": True,          # use the trained profile (wizard) when there is one
    "first_run_wizard": True,        # open the training wizard when no profile exists
    "user_lock": False,              # only the enrolled user's hands (when enrolled); off by default in v3
    "lock_every_s": 0.5,             # face check interval while a hand is in view
    "fullscreen_mode": "maximize",   # maximize | f11
    "ppt_f5_on_fullscreen": True,    # fist->open in PowerPoint edit view starts the show
    "swipe_mirror": False,           # False: moving the hand right = next slide (learned by the wizard)
    "scroll_invert": False,          # True: hand up = scroll down, like dragging a page (learned)
    "thresholds": {
        "arm_hold_s": 0.5,
        "armed_timeout_s": 3.0,
        "flick_max_s": 0.6,          # last fist frame -> first open frame must be closer than this
        "black_hold_s": 1.0,
        "clear_hold_s": 2.0,
        "confirm_timeout_s": 3.0,
        "confirm_hold_s": 0.3,
        "pen_hold_s": 0.5,
        "mouse_exit_open_s": 0.5,
        "mouse_lost_s": 2.0,
        "steady_speed": 1.2,         # hand sizes / s; slower counts as "still"
        "swipe_speed": 3.0,          # hand sizes / s (user swipes 3.4-14, still thumb jitter <2.8)
        "swipe_cooldown_s": 1.0,
        "swipe_session_s": 0.6,      # a swipe session lives this long after the last thumb / fast frame
        "swipe_back_block_s": 2.0,   # opposite direction blocked after a swipe (return stroke)
        "grab_dist": 0.8,            # hand sizes the grabbed fist must travel down / up
        "grab_window_s": 0.8,        # ... within this time after closing the hand
        "grab_open_s": 1.0,          # the hand must have been open this recently before the grab
        "confirm_frames": 2,         # a shape counts after this many frames in a row
        "min_conf": 0.55,            # ... each with at least this classifier confidence
        "pinch_press": 0.25,         # thumb-index distance / hand size
        "pinch_release": 0.38,
        "click_freeze_s": 0.15,
        "laser_hold_s": 0.4,
        "point_hold_s": 0.35,        # side-point: first step after this hold
        "point_repeat_s": 0.8,       # ... then one step per this while still pointing
        "laser_exit_s": 0.7,
        "scroll_hold_s": 0.4,
        "scroll_exit_s": 0.4,
        "scroll_deadzone": 0.4,      # hand sizes around the start height that do nothing
        "scroll_speed": 8.0,         # wheel notches / s per hand size beyond the dead zone
    },
    "mouse": {
        "size": [0.35, 0.35],             # frame fraction mapped to the screen, centred on the hand at entry
        "sensitivity": 1.0,               # >1 shrinks the region -> faster pointer
        "min_cutoff": 1.0,                # One Euro filter
        "beta": 4.0,                      # speed adaptivity, in screen-fractions/s
    },
    "notes_match": ["samsungnotes", "samsung notes"],
    # ---- v3: phone / tablet camera over USB (GestureCam app, adb forward; no Wi-Fi) ----
    "phone_camera": True,            # switch to an attached Android device automatically
    "phone_facing": "front",         # front | back
    "phone_width": 1280,             # 1920x1080 or 1280x720
    "phone_height": 720,
    "phone_fps": 30,
    "phone_jpeg_quality": 90,       # q70 flipped a borderline V sign to "point" in tests; q90 never did
    "phone_encoder": "auto",         # auto (= YUV + libjpeg-turbo, measured fastest) | hw (camera ISP JPEG) | yuv
    "phone_lock_camera": True,       # lock exposure / white balance / focus after 1.5 s
    "phone_zone": [0.0, 0.0, 1.0, 1.0],   # gesture zone for a new phone camera (the webcam keeps "zone")
    "mouse_click": "pinch",          # pinch (v2) | fist: fist = click / drag, fist -> open = maximize,
                                     # open -> fist = carry the window, close_pose = close it
    "close_pose": None,              # a taught shape (e.g. "dislike") that closes the window under the pointer
    "mouse_pose": "pen",             # shape that starts mouse mode: pen, or a shape taught with tools/teach.py
    "fps_armed": 30,                 # frames per second while armed (the live pointer follows the hand)
    # ---- v3: hand -> screen mapping over all monitors, live pointer -------------------
    "mapping": {
        "mode": "absolute",          # absolute (9-point calibration) | relative (v2 mouse mode)
        "monitor": None,             # None = all monitors, else the monitor index (0 = primary)
        "region": [0.15, 0.1, 0.85, 0.9],   # absolute without calibration: this frame part = all screens
    },
    "overlay": {
        "enabled": True,             # live hand pointer while armed (visual only, never clicks)
        "ready_visible": True,       # a dim pointer while not armed
        "style": "skeleton",         # dot | skeleton | icon
        "size": 1.0,
        "opacity": 0.9,
    },
    "wizard_near_m": [0.5, 1.0],     # training distances shown in the wizard
    "wizard_far_m": [2.0, 3.0],
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        elif k in base:
            base[k] = v
    return base


def load(path=CONFIG_PATH):
    cfg = copy.deepcopy(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        _merge(cfg, raw)
        if raw.get("config_version", 2) < 3:
            cfg["user_lock"] = False          # v3: the user lock is off by default (code and option stay)
            cfg["config_version"] = CONFIG_VERSION
            save(cfg, path)
    except FileNotFoundError:
        save(cfg, path)
    except (OSError, ValueError):
        pass  # broken file: run on defaults, leave the file for the user to fix
    return cfg


def save(cfg, path=CONFIG_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
