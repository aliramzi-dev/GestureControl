"""v3: phone camera over USB, per-camera profiles, monitors / DPI, hand -> screen
mapping, the live pointer, camera orientation and the actions.json table."""
import copy
import ctypes
import json
import math
import os
import socket
import struct
import threading
import time
from ctypes import wintypes

import cv2
import numpy as np
import pytest

from gesturecontrol import camsetup, config, context, overlay, personal, phone, screen
from gesturecontrol.classifier import Obs
from gesturecontrol.state_machine import ARMED, READY, GestureMachine

user32 = ctypes.WinDLL("user32")


# ---- phone: adb parsing, watcher states, stream protocol -------------------------------
def test_parse_devices_and_version():
    out = ("List of devices attached\n* daemon started successfully\n"
           "ABCD1234EFGH  device product:dm3qxxx model:SM_S918B device:dm3q transport_id:1\n"
           "0123456789AB  unauthorized usb:1-1 transport_id:2\nemulator-5554 offline\n")
    d = phone.parse_devices(out)
    assert [x[:2] for x in d] == [("ABCD1234EFGH", "device"), ("0123456789AB", "unauthorized"),
                                  ("emulator-5554", "offline")]
    assert d[0][2]["model"] == "SM_S918B"
    assert phone.parse_version("Packages:\n    versionCode=2 minSdk=26 targetSdk=35") == 2
    assert phone.parse_version("Unable to find package") is None


def test_clock_sync_takes_the_fastest_round_trip():
    c = phone.ClockSync()
    c.add(0, 1_000_000 + 30, 60)          # rtt 60
    c.add(100, 1_000_000 + 101, 102)      # rtt 2: offset 1_000_000
    assert c.offset == 1_000_000 and c.to_local(1_000_500) == 500


class FakeAdb:
    def __init__(self):
        self.devices, self.version, self.calls = "", None, []

    def run(self, *args, serial=None, timeout=15):
        self.calls.append(args)
        if args[:1] == ("devices",):
            return 0, "List of devices attached\n" + self.devices
        if args[:3] == ("shell", "dumpsys", "package"):
            return 0, f"versionCode={self.version}" if self.version else ""
        if args[:1] == ("install",):
            self.version = phone.APK_VERSION
            return 0, "Success"
        return 0, ""


def test_watcher_states_install_once_and_fall_back(monkeypatch):
    monkeypatch.setattr(phone, "usb_phone_present", lambda: False)
    seen = []
    w = phone.DeviceWatcher(lambda *a: seen.append(a), adb_path="adb")
    w.adb = fake = FakeAdb()
    w.poll()
    assert seen[-1][0] == "none"
    fake.devices = "ABCD1234EFGH unauthorized usb:1\n"
    w.poll()
    assert seen[-1][0] == "unauthorized" and "USB debugging" in seen[-1][3]
    fake.devices = "ABCD1234EFGH device model:SM_S918B\n"
    w.poll()
    w.poll()                                            # no change: no second event, no second install
    assert seen[-1][:3] == ("ready", "ABCD1234EFGH", "SM S918B") and len(seen) == 3
    assert sum(1 for c in fake.calls if c[0] == "install") == 1
    assert ("forward", f"tcp:{phone.PORT}", f"localabstract:{phone.SOCKET}") in fake.calls
    assert any(c[:3] == ("shell", "pm", "grant") for c in fake.calls)
    fake.devices = ""                                   # cable pulled ...
    monkeypatch.setattr(phone, "usb_phone_present", lambda: True)
    w.poll()
    assert seen[-1][0] == "no_debug"                    # ... and back as a phone without adb


def _msg(kind, payload):
    return b"GC" + kind + struct.pack(">I", len(payload)) + payload


def fake_app(srv, frames, rot):
    """What GestureCam does on the socket: hello, frames, pongs."""
    conn, _ = srv.accept()
    f = conn.makefile("rb")
    cfg = json.loads(f.readline())
    assert cfg["fps"] == 30 and cfg["facing"] == "front"
    conn.sendall(_msg(b"J", json.dumps({"hello": 1, "ts": "mono", "w": 64, "h": 32}).encode()))
    img = np.zeros((32, 64, 3), np.uint8)
    img[:, :16] = 255                                   # a white band on the left edge
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()

    def pongs():
        try:
            while True:
                line = f.readline()
                if not line:
                    return
                m = json.loads(line)
                if "ping" in m:
                    conn.sendall(_msg(b"J", json.dumps({"pong": m["ping"], "rt": 0, "mono": m["ping"]}).encode()))
        except OSError:
            pass
    threading.Thread(target=pongs, daemon=True).start()
    for _ in range(frames):
        t = time.perf_counter_ns()
        conn.sendall(_msg(b"F", struct.pack(">qqHB", t - 5_000_000, t, rot, 1) + jpeg))
        time.sleep(0.02)
    conn.shutdown(socket.SHUT_RDWR)            # the app going away (FIN even with makefile open)
    conn.close()


def test_phone_camera_reads_newest_frame_upright_and_notices_the_end(monkeypatch):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    monkeypatch.setattr(phone, "PORT", srv.getsockname()[1])
    threading.Thread(target=fake_app, args=(srv, 15, 90), daemon=True).start()
    cam = phone.PhoneCamera("X", "Test", {})
    assert cam.open() and cam.hello["hello"] == 1
    frame = None
    for _ in range(10):
        frame = cam.read() if frame is None else frame
    assert frame is not None and frame.shape == (64, 32, 3)        # turned 90 degrees clockwise
    assert frame[:12].mean() > 200 and frame[-12:].mean() < 50      # the left band is now on top
    time.sleep(0.1)
    cam.read()
    assert 4 < cam.stat["lat_ms"] < 100 and cam.stat["phone_ms"] == pytest.approx(5.0, abs=0.1)
    time.sleep(0.5)                                    # the app closes the socket
    while cam.read() is not None:
        pass
    assert cam.fails >= 100                            # the engine reopens at once
    cam.release()
    srv.close()


# ---- per-camera profiles ---------------------------------------------------------------
def test_each_camera_has_its_own_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(personal, "PROFILE_ROOT", tmp_path)
    assert personal.use_camera("webcam") == tmp_path
    personal.save_camera({"rotate": 0})
    p = personal.use_camera("phone-ABCD1234EFGH")
    assert p == tmp_path / "cameras" / "phone-ABCD1234EFGH" and p.is_dir()
    assert personal.load_camera() == {}
    personal.save_camera({"rotate": 90, "mirror": True})
    assert personal.load_camera() == {"rotate": 90, "mirror": True}
    personal.use_camera("webcam")
    assert personal.load_camera() == {"rotate": 0}
    assert personal.camera_dir("phone-a/b:c").name == "phone-a_b_c"
    monkeypatch.undo()
    personal.use_camera("webcam")


def test_switching_camera_does_not_carry_tuned_thresholds(tmp_path, monkeypatch):
    from gesturecontrol.app import Engine
    monkeypatch.setattr(personal, "PROFILE_ROOT", tmp_path)
    personal.use_camera("webcam")
    cfg = copy.deepcopy(config.DEFAULTS)
    base = cfg["thresholds"]["swipe_speed"]

    class Tuned:
        kind, thresholds, directions = "knn", {"swipe_speed": base + 2}, {"swipe_mirror": True}
    monkeypatch.setattr(personal, "load_model",
                        lambda folder=None: Tuned() if personal.PROFILE_DIR == tmp_path else None)
    e = Engine(cfg)
    assert cfg["thresholds"]["swipe_speed"] == base + 2 and cfg["swipe_mirror"] is True
    e._open_source(("phone", "S1", "Tab"), 0.0)
    assert cfg["thresholds"]["swipe_speed"] == base and cfg["swipe_mirror"] is False
    assert e.cam_id == "phone-S1" and e.need_setup == "phone-S1" and e.zone == cfg["phone_zone"]
    e._open_source(("webcam", None, "Laptop webcam"), 0.0)
    assert cfg["thresholds"]["swipe_speed"] == base + 2 and e.zone is cfg["zone"]
    monkeypatch.undo()
    personal.use_camera("webcam")


# ---- monitors, DPI, mapping ----------------------------------------------------------------
STACKED = [{"rect": (0, 0, 1920, 1080), "dpi": 120, "primary": True},           # laptop
           {"rect": (0, -1080, 1920, 0), "dpi": 96, "primary": False}]          # TV above it
SIDE = [{"rect": (0, 0, 1920, 1080), "dpi": 96, "primary": True},
        {"rect": (1920, 200, 3200, 920), "dpi": 144, "primary": False}]         # smaller, lower: gaps


def test_real_monitors_in_pmv2():
    assert screen.pmv2_thread()
    mons = screen.monitors()
    assert mons and mons[0]["primary"] and all(m["dpi"] >= 96 for m in mons)
    vx, vy, vw, vh = (user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
    assert screen.union(mons) == (vx, vy, vx + vw, vy + vh)        # physical virtual desktop


def test_homography_roundtrip_and_error():
    h_true = np.array([[3000.0, 150, -200], [-80, -2600, 1500], [0.05, 0.1, 1]])
    src = [(x, y) for y in (0.2, 0.5, 0.8) for x in (0.25, 0.5, 0.75)]
    dst = [screen.apply_h(h_true, *p) for p in src]
    h = screen.fit_homography(src, dst)
    rms, worst = screen.reprojection_px(h, src, dst)
    assert rms < 1e-6 and worst < 1e-6
    noise = np.random.default_rng(1).normal(0, 3, len(dst))
    noisy = [(u + n, v) for (u, v), n in zip(dst, noise)]
    assert screen.reprojection_px(screen.fit_homography(src, noisy), src, noisy)[0] < 6


@pytest.mark.parametrize("mons", [STACKED, SIDE])
def test_calibration_targets_lie_on_monitors(mons):
    pts = screen.calib_targets(mons)
    assert len(pts) == 9
    on = [screen.monitor_at(mons, *p) for p in pts]
    assert None not in on and set(on) == set(range(len(mons)))        # every monitor gets targets


def test_mapper_absolute_relative_and_single_monitor():
    m = screen.Mapper(STACKED, "absolute", region=(0.2, 0.1, 0.8, 0.9))
    assert m(0.2, 0.1) == (0, -1080) and m(0.8, 0.9) == (1919, 1079)
    assert m(0.5, 0.5) == pytest.approx((960, 0), abs=1)
    assert m(-1, 5) == (0, 1079)                                     # clamped into the desktop
    only_tv = screen.Mapper(STACKED, "absolute", monitor=1, region=(0, 0, 1, 1))
    assert only_tv(0.5, 0.9)[1] < 0                                  # stays on the TV
    rel = screen.Mapper(STACKED, "relative", rel_size=(0.35, 0.35))
    assert rel(0.3, 0.4, center=(0.3, 0.4)) == pytest.approx((960, 0), abs=1)
    side = screen.Mapper(SIDE, "absolute", region=(0, 0, 1, 1))
    x, y = side(0.99, 0.02)                                          # in the gap above monitor 2
    assert screen.monitor_at(SIDE, x, y) == 1
    h = [[1920, 0, 0], [0, 2160, -1080], [0, 0, 1]]                  # calibrated: whole frame = both screens
    assert screen.Mapper(STACKED, homography=h)(0.5, 0.25) == pytest.approx((960, -540))
    assert screen.to_input(STACKED, 0, -1080) == (0, 0) and screen.to_input(STACKED, 1919, 1079) == (1, 1)


def test_sendinput_lands_on_each_monitor_centre_in_physical_pixels():
    """The real pointer is moved to the centre of every monitor and read back (PMv2),
    then put back where it was."""
    from gesturecontrol.actions import move_abs
    screen.pmv2_thread()
    mons = screen.monitors()
    old = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(old))
    try:
        for mon in mons:
            l, t, r, b = mon["rect"]
            cx, cy = (l + r) // 2, (t + b) // 2
            move_abs(*screen.to_input(mons, cx, cy))
            time.sleep(0.05)
            p = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(p))
            assert abs(p.x - cx) <= 1 and abs(p.y - cy) <= 1, (mon, p.x, p.y)
    finally:
        user32.SetCursorPos(old.x, old.y)


# ---- live pointer -------------------------------------------------------------------------
LM = [(0.0, 0.5)] + [(0.1 * (i % 4) - 0.15, -0.1 * (i // 4)) for i in range(20)]


def test_pointer_image_styles_fade_and_dim():
    cfg = {"style": "skeleton", "opacity": 0.9}
    st = {"mode": ARMED, "pose": "open", "progress": 0.5, "lm": LM, "seen": 10.0}
    img, (cx, cy) = overlay.pointer_image(st, 1.0, cfg, 10.0)
    a = np.asarray(img)[..., 3]
    assert img.size == (150, 150) and a[cy, cx] > 200                   # the dot
    assert a[75:, 75:].max() > 0                                        # the skeleton next to it
    big, _ = overlay.pointer_image(st, 1.5, cfg, 10.0)
    assert big.size == (225, 225)                                       # 144-dpi monitor: scaled
    assert overlay.pointer_image(st, 1.0, cfg, 10.0 + overlay.FADE_S + 0.01)[0] is None   # hand lost: gone
    half, _ = overlay.pointer_image(st, 1.0, cfg, 10.0 + overlay.FADE_S / 2)
    assert 0 < np.asarray(half)[cy, cx, 3] < a[cy, cx]                  # fading, at the last spot
    dim, (dx, dy) = overlay.pointer_image(dict(st, mode=READY), 1.0, cfg, 10.0)
    assert np.asarray(dim)[dy, dx, 3] < a[cy, cx] / 2 and np.asarray(dim)[100:, 100:, 3].max() == 0
    dot, _ = overlay.pointer_image(st, 1.0, dict(cfg, style="dot"), 10.0)
    assert np.asarray(dot)[100:, 100:, 3].max() == 0
    icon, _ = overlay.pointer_image(st, 1.0, dict(cfg, style="icon"), 10.0)
    assert np.asarray(icon)[75:, 75:, 3].max() > 0


def test_premultiplied_alpha():
    from PIL import Image
    px = overlay.premultiplied_bgra(Image.new("RGBA", (1, 1), (200, 100, 50, 128)))[0, 0]
    assert list(px) == [50 * 128 // 255, 100 * 128 // 255, 200 * 128 // 255, 128]


def test_overlay_window_is_click_through_topmost_and_follows():
    ov = overlay.Overlay({"enabled": True, "style": "skeleton", "size": 1.0, "opacity": 0.9})
    ov.start()
    assert ov.ready.wait(3)
    try:
        mons = ov.mons
        l, t, r, b = mons[-1]["rect"]
        x, y = (l + r) // 2, (t + b) // 2
        ov.push({"show": True, "x": x, "y": y, "mode": ARMED, "pose": "fist", "progress": 0, "lm": LM,
                 "seen": time.monotonic() + 5})
        time.sleep(0.3)
        hwnd = ov.pointer.hwnd
        ex = user32.GetWindowLongW(hwnd, -20)
        assert ex & 0x20 and ex & 0x08 and ex & 0x80000 and ex & 0x08000000   # transparent topmost layered noactivate
        assert user32.IsWindowVisible(hwnd)
        screen.pmv2_thread()
        rc = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rc))
        dot = int(max(int(150 * mons[-1]["dpi"] / 96), 40) * 0.28)
        assert (rc.left + dot, rc.top + dot) == (x, y)                 # the dot sits on the hand's spot
        assert user32.GetForegroundWindow() != hwnd
        ov.push({"show": False})
        time.sleep(0.2)
        assert not user32.IsWindowVisible(hwnd)
    finally:
        ov.stop()


class FakeOverlay:
    def __init__(self):
        self.states = []
        self.render_ms = 0.0

    def push(self, st):
        self.states.append(st)


def obs(x=0.5, y=0.5, pose="open"):
    return Obs(pose=pose, palm=True, x=x, y=y, size=0.1, pinch=0.5)


def test_engine_pointer_follows_when_armed_fades_when_lost():
    from gesturecontrol.app import Engine
    cfg = copy.deepcopy(config.DEFAULTS)
    e = Engine(cfg)
    e.mons = STACKED
    e.build_mapper()
    e.overlay = ov = FakeOverlay()
    lm = [(600 + i, 300 + i) for i in range(21)]
    e.machine.mode = ARMED
    for k in range(5):
        e._push_pointer(1.0 + k / 30, obs(0.5, 0.5), (lm, "right"), 1280, None)
    p = ov.states[-1]
    assert p["show"] and p["mode"] == ARMED and len(p["lm"]) == 21
    assert screen.monitor_at(STACKED, p["x"], p["y"]) is not None
    e._push_pointer(1.5, None, None, 1280, None)                     # hand lost: last spot, still shown
    assert ov.states[-1]["show"] and ov.states[-1]["seen"] == p["seen"] and ov.states[-1]["x"] == p["x"]
    e._push_pointer(4.0, None, None, 1280, None)
    assert not ov.states[-1]["show"]
    e._push_pointer(5.0, obs(), (lm, "right"), 1280, capture=lambda fr: None)   # wizard / setup: hidden
    assert not ov.states[-1]["show"]
    cfg["enabled"] = False
    e._push_pointer(6.0, obs(), (lm, "right"), 1280, None)
    assert not ov.states[-1]["show"]


def test_not_armed_runs_nothing():
    m = GestureMachine(copy.deepcopy(config.DEFAULTS))
    m.mapper = screen.Mapper(STACKED)
    assert m.mode == READY and m.update(1.0, obs(pose="fist"), "ppt_show") == []


def test_mouse_mode_uses_the_same_mapping_as_the_pointer():
    m = GestureMachine(copy.deepcopy(config.DEFAULTS))
    m.mapper = screen.Mapper(STACKED, region=(0.2, 0.1, 0.8, 0.9))
    m.mouse_center = (0.5, 0.5)
    assert m.map_pointer(0.8, 0.9) == pytest.approx(screen.to_input(STACKED, 1919, 1079))


# ---- camera orientation ------------------------------------------------------------------
UP = [(100.0, 200.0)] + [(100.0 + 3 * (i % 4), 200.0 - 10 * (i // 4 + 1)) for i in range(20)]


def pipeline(lm, raw_rot, fix, mirror, w=400):
    """Where a hand that is upright in the scene ends up after: the phone delivering it
    turned by raw_rot, the engine's extra rotation fix, then the engine mirror (unless
    the mirror flag cancels it). Points only, same geometry as cv2.rotate / cv2.flip."""
    def rot(pts, deg):
        for _ in range(deg // 90 % 4):                   # 90 deg clockwise: (x, y) -> (-y, x)
            pts = [(-y, x) for x, y in pts]
        return pts
    pts = rot(rot(lm, raw_rot), fix)
    return pts if mirror else [(w - x, y) for x, y in pts]


@pytest.mark.parametrize("raw", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
def test_rotation_fix_makes_the_hand_upright(raw, mirror):
    seen = pipeline(UP, raw, 0, mirror)
    fix = camsetup.rotation_fix([(seen, "right")] * 8, mirror)
    assert round(camsetup.finger_angle(pipeline(UP, raw, fix, mirror))) % 360 == 0


def test_mirror_fix_and_steady_point():
    assert camsetup.mirror_fix([(UP, "left")] * 7 + [(UP, "right")]) is True
    assert camsetup.mirror_fix([(UP, "right")] * 8) is False
    assert camsetup.mirror_fix([(UP, "right")] * 3) is None
    assert camsetup.steady_point([(0.5, 0.5), (0.505, 0.5), (0.5, 0.498), (0.502, 0.503)]) == \
        pytest.approx((0.501, 0.5), abs=0.002)
    assert camsetup.steady_point([(0.5, 0.5), (0.6, 0.5), (0.5, 0.5), (0.5, 0.5)]) is None
    assert round(camsetup.finger_angle([(0, 0)] * 9 + [(10, 0)] + [(0, 0)] * 11)) == 90
    assert math.isclose(camsetup.finger_angle([(0, 0)] * 9 + [(0, -10)] + [(0, 0)] * 11), 0)


# ---- actions.json ------------------------------------------------------------------------
def old_route(intent, ctx, cfg):
    """The v2 hard-coded router, kept as the reference the default table must reproduce."""
    name = intent[0]
    if name == "toggle_fullscreen":
        if ctx == "ppt_show":
            return []
        if ctx == "ppt_edit" and cfg["ppt_f5_on_fullscreen"]:
            return [("keys", ["F5"])]
        if cfg["fullscreen_mode"] == "f11":
            return [("keys", ["F11"])]
        return [("window", "toggle")]
    if name == "minimize":
        return [] if ctx == "ppt_show" else [("window", "minimize")]
    if name == "restore_min":
        return [] if ctx == "ppt_show" else [("window", "restore_min")]
    if name == "end_show":
        return [("keys", ["ESCAPE"])] if ctx == "ppt_show" else []
    if name in ("next", "prev", "point_next", "point_prev"):
        nxt = name in ("next", "point_next")
        if ctx == "ppt_show":
            return [("keys", ["RIGHT" if nxt else "LEFT"])]
        if ctx == "ppt_edit":
            return [("keys", ["NEXT" if nxt else "PRIOR"])]
        return []
    if name == "laser_on":
        return [("keys", ["CONTROL", "L"])] if ctx == "ppt_show" else []
    if name == "laser_off":
        return [("keys", ["CONTROL", "A"])] if ctx == "ppt_show" else []
    if name == "wheel":
        return [] if ctx == "ppt_show" else [("mouse", "wheel", intent[1])]
    if name == "black":
        return [("keys", ["B"])] if ctx == "ppt_show" else []
    if name == "clear_ok":
        return [("keys", ["CONTROL", "A"]), ("keys", ["DELETE"])] if ctx == "notes" else []
    if name == "move":
        return [("mouse", "move", intent[1], intent[2])]
    if name in ("down", "up"):
        return [("mouse", name)]
    return []


def test_default_table_reproduces_every_v2_route():
    intents = [(k,) for k in context.DEFAULT_ACTIONS] + [("wheel", 2), ("move", 0.1, 0.2), ("down",), ("up",),
                                                         ("armed",), ("mouse_on",)]
    for f5 in (True, False):
        for mode in ("maximize", "f11"):
            cfg = dict(copy.deepcopy(config.DEFAULTS), ppt_f5_on_fullscreen=f5, fullscreen_mode=mode)
            for it in intents:
                for ctx in ("ppt_show", "ppt_edit", "notes", "other"):
                    assert context.route(it, ctx, cfg, context.DEFAULT_ACTIONS) == old_route(it, ctx, cfg), (it, ctx)


def test_actions_json_is_written_read_validated_and_reloaded(tmp_path):
    path = tmp_path / "actions.json"
    context.load_actions(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "_help" in data and data["minimize"] == {"ppt_show": [], "*": [["window", "minimize"]]}
    cfg = copy.deepcopy(config.DEFAULTS)
    data["black"]["notes"] = [["keys", "CONTROL", "Z"]]              # a user change
    data["minimize"]["other"] = [["keys", "NOT_A_KEY"]]              # broken: ignored, default kept
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (time.time() + 5, time.time() + 5))
    try:
        assert context.reload_if_changed()
        assert context.route(("black",), "notes", cfg) == [("keys", ["CONTROL", "Z"])]
        assert context.route(("minimize",), "other", cfg) == [("window", "minimize")]
    finally:
        context.ACTIONS = copy.deepcopy(context.DEFAULT_ACTIONS)
        context._loaded = (None, None)


# ---- config migration ------------------------------------------
def test_v2_config_gets_the_user_lock_switched_off(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"user_lock": True, "hand": "left"}), encoding="utf-8")
    cfg = config.load(path)
    assert cfg["user_lock"] is False and cfg["hand"] == "left" and cfg["overlay"]["enabled"] is True
    assert json.loads(path.read_text(encoding="utf-8"))["config_version"] == 3
    path.write_text(json.dumps({"user_lock": True, "config_version": 3}), encoding="utf-8")
    assert config.load(path)["user_lock"] is True                   # a v3 choice is respected


# ---- checkpoint: real hand photos through the whole phone path -----------------------------
UNROTATE = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 270: cv2.ROTATE_90_CLOCKWISE}


def serve_photo(srv, img, rot, frames=6):
    """Fake GestureCam sending a photo the way a phone sensor delivers it: turned
    against the device (rot = the clockwise turn that makes it upright), JPEG q90 (the default)."""
    conn, _ = srv.accept()
    conn.makefile("rb").readline()
    conn.sendall(_msg(b"J", json.dumps({"hello": 1, "ts": "mono"}).encode()))
    raw = cv2.rotate(img, UNROTATE[rot])
    jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    for _ in range(frames):
        t = time.perf_counter_ns()
        conn.sendall(_msg(b"F", struct.pack(">qqHB", t, t, rot, 1) + jpeg))
        time.sleep(0.03)
    conn.shutdown(socket.SHUT_RDWR)
    conn.close()


@pytest.mark.parametrize("rot", [90, 270])
@pytest.mark.parametrize("name,pose", [("fist", "fist"), ("thumb_up", "thumb_up"), ("victory", "victory"),
                                       ("pointing_up", "point"), ("tasks_victory", "victory")])
def test_phone_path_recognizes_real_hands(monkeypatch, rot, name, pose):
    from pathlib import Path
    from gesturecontrol.app import resource
    from gesturecontrol.classifier import observe
    from gesturecontrol.vision import HandTracker
    img = cv2.imread(str(Path(__file__).parent / "data" / f"{name}.jpg"))
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    monkeypatch.setattr(phone, "PORT", srv.getsockname()[1])
    threading.Thread(target=serve_photo, args=(srv, img, rot), daemon=True).start()
    cam = phone.PhoneCamera("X", "Test", {})
    assert cam.open()
    frame = None
    while frame is None:
        frame = cam.read()
    cam.release()
    srv.close()
    assert frame.shape[:2] == img.shape[:2]                          # upright again
    frame = cv2.flip(frame, 1)                                       # the engine's mirror view
    tr = HandTracker(resource("models/hand_landmarker.task"))
    try:
        res = tr.process(frame, (0, 0, frame.shape[1], frame.shape[0]), 1.0, "any")
    finally:
        tr.close()
    assert res is not None
    assert observe(res[0], res[1], frame.shape[1], frame.shape[0]).pose == pose
    if name == "tasks_victory":
        assert res[1] == "right"                                     # left/right label still correct



# ---- the user's own mouse: fist click, maximize, carry and close windows -------------------
def fist_mouse(mods=None):
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg.update({"mouse_click": "fist", "mouse_pose": "mouse", "close_pose": "dislike", **(mods or {})})
    m = GestureMachine(cfg)
    m.mapper = screen.Mapper(STACKED)
    m._enter_mouse(0.0, obs(pose="mouse"), [])
    return m


def run(m, seq, t0=0.1, dt=1 / 15):
    out, t = [], t0
    for pose, n in seq:
        for _ in range(n):
            out += [i[0] for i in m.update(t, obs(pose=pose) if pose else None, "other") if i[0] != "move"]
            t += dt
    return out


def test_fist_click_drag_and_maximize():
    m = fist_mouse()
    assert run(m, [("mouse", 5), ("fist", 4), ("none", 3), ("fist", 3), ("mouse", 5)]) == ["down", "up"]   # blur ignored
    m = fist_mouse()
    assert run(m, [("mouse", 5), ("fist", 5), ("open", 3)]) == ["down", "up", "maximize_here"]
    assert m.mode == "mouse"                                        # a short open hand does not leave


def test_open_to_fist_carries_the_window_and_open_drops_it():
    m = fist_mouse()
    assert run(m, [("mouse", 3), ("open", 6), ("fist", 10), ("open", 4)]) == ["grab_window", "drop_window"]
    m = fist_mouse()
    assert run(m, [("open", 3), ("fist", 4), (None, 3)]) == ["grab_window"]
    assert run(m, [(None, 40)], t0=1.0) == ["drop_window", "mouse_off"]       # hand lost: let go, leave


def test_dislike_closes_once_and_long_open_hand_leaves():
    m = fist_mouse()
    assert run(m, [("mouse", 3), ("dislike", 12), ("mouse", 3), ("dislike", 12)]) == ["close_here", "close_here"]
    m = fist_mouse()
    assert run(m, [("mouse", 3), ("open", 25)]) == ["mouse_off"]
    assert run(fist_mouse({"close_pose": None}), [("dislike", 12)]) == []


def test_pointer_window_actions_route():
    cfg = copy.deepcopy(config.DEFAULTS)
    for n in ("grab_window", "drop_window", "maximize_here", "close_here"):
        assert context.route((n,), "ppt_show", cfg) == [("at_pointer", n)]



def test_click_rewinds_the_pointer_holds_it_still_and_releases_when_the_fist_ends():
    m = fist_mouse({"mouse": dict(config.DEFAULTS["mouse"], min_cutoff=100.0, beta=0.0)})   # no smoothing
    out, t = [], 0.1
    def step(pose, x):
        nonlocal t
        r = m.update(t, Obs(pose=pose, palm=True, x=x, y=0.5, size=0.1, pinch=0.5), "other")
        t += 1 / 15
        return r
    for _ in range(10):
        step("mouse", 0.50)
    before = m.map_pointer(0.50, 0.5)
    for k in range(4):                                  # closing the hand drags the palm sideways
        step("other", 0.50 + 0.01 * (k + 1))
    r = step("fist", 0.54)
    names = [i[0] for i in r]
    assert names.index("down") > 0 and r[names.index("down") - 1][1:] == pytest.approx(before, abs=0.003)
    held = [i for k in range(6) for i in step("fist", 0.545)]
    assert not [i for i in held if i[0] == "move"]       # still while the click is held
    rel = [i[0] for k in range(5) for i in step("other", 0.545)]
    assert rel.count("up") == 1                          # released although the shape is not recognized


def test_a_moving_fist_drags():
    m = fist_mouse()
    out, t = [], 0.1
    for k in range(30):
        pose = "mouse" if k < 8 else "fist"
        x = 0.5 if k < 12 else 0.5 + (k - 12) * 0.01
        out += m.update(t, Obs(pose=pose, palm=True, x=x, y=0.5, size=0.1, pinch=0.5), "other")
        t += 1 / 15
    names = [i[0] for i in out]
    assert names.count("down") == 1 and "up" not in names and names[-1] == "move"   # dragging


def test_dislike_from_a_real_photo_closes_the_window():
    from pathlib import Path
    from gesturecontrol.app import resource
    from gesturecontrol.classifier import observe, thumb_down
    from gesturecontrol.vision import HandTracker
    data = Path(__file__).parent / "data"
    found = {}
    for name in ("tasks_thumbs_down", "tasks_thumbs_up", "fist", "pointing_up"):
        img = cv2.flip(cv2.imread(str(data / f"{name}.jpg")), 1)
        tr = HandTracker(resource("models/hand_landmarker.task"))
        try:
            res = tr.process(img, (0, 0, img.shape[1], img.shape[0]), 1.0, "any")
        finally:
            tr.close()
        found[name] = observe(res[0], res[1], img.shape[1], img.shape[0])
    assert found["tasks_thumbs_down"].thumb_down
    assert not any(found[n].thumb_down for n in ("tasks_thumbs_up", "fist", "pointing_up"))
    m = fist_mouse()
    o = found["tasks_thumbs_down"]
    out = [i[0] for k in range(10) for i in m.update(0.1 + k / 15, o, "other")]
    assert out.count("close_here") == 1
