"""v3 benchmark: phone camera over USB vs laptop webcam, armed at 30 fps with the live
pointer drawn on every monitor. No frames are stored.

    .venv\\Scripts\\python tools\\bench_v3.py      (close GestureControl.exe first)

Writes tools/benchmarks/v3-<time>.json.
"""
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gesturecontrol import config, screen  # noqa: E402
from gesturecontrol.app import resource  # noqa: E402
from gesturecontrol.overlay import Overlay  # noqa: E402
from gesturecontrol.phone import DeviceWatcher, PhoneCamera  # noqa: E402
from gesturecontrol.vision import Camera, HandTracker, MotionGate, RoiPicker  # noqa: E402

P = psutil.Process()
CORES = psutil.cpu_count()
LM = [(0.0, 0.5)] + [(0.1 * (i % 4) - 0.15, -0.1 * (i // 4)) for i in range(20)]


def gpu_pct(result, secs=5):
    """This process' GPU engine utilisation (Windows performance counters), into result["gpu_pct"]."""
    ps = (f"$s=(Get-Counter '\\GPU Engine(pid_{P.pid}_*)\\Utilization Percentage' -SampleInterval 1 "
          f"-MaxSamples {secs} -ErrorAction SilentlyContinue).CounterSamples; "
          f"if ($s) {{ ($s | Measure-Object CookedValue -Sum).Sum / {secs} }} else {{ 0 }}")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=secs + 30, creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()
        result["gpu_pct"] = round(float(out.replace(",", ".").splitlines()[-1]), 2)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        result["gpu_pct"] = None


def sweep(overlay, mons):
    """A pointer moving over every monitor, with a progress ring."""
    l, t, r, b = screen.union(mons)
    a = time.monotonic() * 1.3
    overlay.push({"show": True, "x": int((l + r) / 2 + math.cos(a) * (r - l) * 0.4),
                  "y": int((t + b) / 2 + math.sin(a) * (b - t) * 0.4), "mode": "armed", "pose": "open",
                  "progress": a % 1.0, "lm": LM, "seen": time.monotonic()})


def run(name, cam, fps, secs, tracker=None, overlay=None, mons=None, gpu=False):
    gate, picker = MotionGate(), RoiPicker()
    times, n, res = [], 0, {}
    g = threading.Thread(target=gpu_pct, args=(res,)) if gpu else None
    if g:
        g.start()
    P.cpu_percent(None)
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        start = time.monotonic()
        tp = time.perf_counter()
        frame = cam.read()
        if frame is None:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        gate(frame, [0, 0, 1, 1], 0.002)
        if tracker is not None:                       # MediaPipe on every frame: the worst case
            tracker.candidates(frame, picker.search(w, h, [0, 0, 1, 1], None), time.monotonic(), "any")
        if overlay is not None:
            sweep(overlay, mons)
        times.append((time.perf_counter() - tp) * 1000)
        n += 1
        time.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))
    one = P.cpu_percent(None)
    dt = time.monotonic() - t0
    if g:
        g.join()
    r = {"target_fps": fps, "achieved_fps": round(n / dt, 1), "cpu_pct_one_core": round(one, 1),
         "cpu_pct_total": round(one / CORES, 2), "frame_ms_p50": round(float(np.median(times)), 1) if times else None,
         "rss_mb": round(P.memory_info().rss / 2 ** 20), **res}
    if isinstance(cam, PhoneCamera):
        r.update(capture_to_frame_ms=round(cam.stat["lat_ms"]), camera_fps=cam.stat["fps"],
                 phone_encode_ms=round(cam.stat["enc_ms"], 1))
    if overlay is not None:
        r["overlay_render_ms"] = round(overlay.render_ms, 2)
    print(name, r)
    return r


def main():
    out = {"machine": {"cpu": f"{CORES} logical cores", "when": time.strftime("%Y-%m-%d %H:%M")}, "modes": {}}
    screen.pmv2_thread()
    mons = screen.monitors()
    out["monitors"] = mons
    tracker = HandTracker(resource("models/hand_landmarker.task"))
    ov = Overlay({"enabled": True, "style": "skeleton", "size": 1.0, "opacity": 0.9})
    ov.start()
    ov.ready.wait(3)

    res = {}
    g = threading.Thread(target=gpu_pct, args=(res,))
    g.start()
    P.cpu_percent(None)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10:                  # the overlay alone at 30 fps
        sweep(ov, mons)
        time.sleep(1 / 30)
    one = P.cpu_percent(None)
    g.join()
    out["overlay_only_30fps"] = {"cpu_pct_one_core": round(one, 1), "cpu_pct_total": round(one / CORES, 2),
                                 "render_ms": round(ov.render_ms, 2), **res}
    print("overlay only", out["overlay_only_30fps"])
    ov.push({"show": False})

    states = []
    DeviceWatcher(lambda *a: states.append(a)).poll()
    if states and states[-1][0] == "ready":
        cam = PhoneCamera(states[-1][1], states[-1][2], config.DEFAULTS)
        for _ in range(10):
            if cam.open():
                break
            time.sleep(0.5)
        time.sleep(2)
        out["phone"] = cam.hello
        out["modes"]["phone_idle_5fps_gate"] = run("phone idle", cam, 5, 15)
        out["modes"]["phone_active_12fps_mediapipe"] = run("phone active", cam, 12, 20, tracker)
        out["modes"]["phone_armed_30fps_mediapipe_overlay"] = run("phone armed", cam, 30, 20, tracker, ov, mons,
                                                                  gpu=True)
        cam.release()
    ov.push({"show": False})
    cam = Camera(0, 1280, 720)
    if cam.open():
        out["modes"]["webcam_active_12fps_mediapipe"] = run("webcam active", cam, 12, 20, tracker)
        out["modes"]["webcam_armed_30fps_mediapipe_overlay"] = run("webcam armed", cam, 30, 20, tracker, ov, mons)
        cam.release()
    ov.stop()
    tracker.close()
    path = ROOT / "tools" / "benchmarks" / time.strftime("v3-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("->", path)


if __name__ == "__main__":
    main()
