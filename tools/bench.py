"""GestureControl benchmark: real camera, real model, the user's recorded hand.

    .venv\\Scripts\\python tools\\bench.py          (close GestureControl.exe first: it holds the camera)

Writes tools/benchmarks/<time>.json. No frames are stored.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gesturecontrol import config  # noqa: E402
from gesturecontrol.app import resource  # noqa: E402
from gesturecontrol.classifier import classify, observe, true_hand  # noqa: E402
from gesturecontrol.context import route  # noqa: E402
from gesturecontrol.state_machine import GestureMachine  # noqa: E402
from gesturecontrol.vision import Camera, HandTracker, MotionGate, RoiPicker  # noqa: E402
from gesturecontrol import personal  # noqa: E402
from gesturecontrol.personal import PoseFilter  # noqa: E402
from gesturecontrol.userlock import FaceFinder  # noqa: E402

P = psutil.Process()
OUT = {}


def pct(v, q):
    return round(float(np.percentile(v, q)), 2) if v else None


def section(name):
    print(f"\n== {name}")


def startup():
    section("startup")
    t = time.perf_counter()
    tr = HandTracker(resource("models/hand_landmarker.task"))
    model_s = time.perf_counter() - t
    cam = Camera(0, 1280, 720)
    t = time.perf_counter()
    ok = cam.open()
    cam_s = time.perf_counter() - t
    r = {"model_load_s": round(model_s, 2), "camera_open_s": round(cam_s, 2), "camera_ok": ok,
         "backend": cam.cap.getBackendName() if ok else None}
    print(r)
    OUT["startup"] = r
    return tr, cam


def run_mode(tr, cam, name, fps, secs, use_mp, roi_mode, model=None, faces=None):
    """Run the real per-frame pipeline at a target fps and time every stage.
    model: the v2 personal model; faces: v2 user lock face check every 0.5 s
    (worst case: the engine only runs it while a hand is in view)."""
    cfg = config.DEFAULTS
    gate, picker, sm, flt = MotionGate(), RoiPicker(), GestureMachine(cfg), PoseFilter()
    last_face = -1e9
    stages = {k: [] for k in ("read", "flip", "gate", "mediapipe", "face", "classify_sm", "frame_total")}
    P.cpu_percent(None)
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < secs:
        s = time.perf_counter()
        f = cam.read()
        a = time.perf_counter()
        f = cv2.flip(f, 1)
        b = time.perf_counter()
        gate(f, cfg["zone"], cfg["motion_threshold"])
        c = time.perf_counter()
        res = None
        if use_mp:
            roi = picker.search(1280, 720, cfg["zone"], None) if roi_mode == "roi" else (0, 0, 1280, 720)
            res = tr.process(f, roi, time.monotonic(), "any")
        d = time.perf_counter()
        if faces is not None and d - last_face >= 0.5:
            faces.find(f)
            last_face = d
        d2 = time.perf_counter()
        o = observe(res[0], res[1], 1280, 720, model) if res else None
        if o is not None:
            o.pose = flt(time.monotonic(), o.pose, o.conf)
        for i in sm.update(time.monotonic(), o, "other"):
            route(i, "other", cfg)
        e = time.perf_counter()
        for k, v in zip(stages, (a - s, b - a, c - b, d - c, d2 - d, e - d2, e - a)):
            stages[k].append(v * 1000)
        n += 1
        time.sleep(max(0, 1 / fps - (time.perf_counter() - s)))
    dt = time.perf_counter() - t0
    one_core = P.cpu_percent(None)
    r = {"target_fps": fps, "achieved_fps": round(n / dt, 1),
         "cpu_pct_one_core": round(one_core, 1),
         "cpu_pct_total": round(one_core / psutil.cpu_count(), 2),
         "rss_mb": round(P.memory_info().rss / 2 ** 20)}
    for k, v in stages.items():
        if k == "mediapipe" and not use_mp:
            continue
        r[k + "_ms"] = {"p50": pct(v, 50), "p95": pct(v, 95)}
    ran = [x for x in stages["face"] if x > 0.05]
    if ran:
        r["face_check_ms"] = {"runs": len(ran), "p50": pct(ran, 50), "p95": pct(ran, 95)}
    print(name, json.dumps(r, ensure_ascii=False))
    OUT.setdefault("modes", {})[name] = r


def range_test():
    """How small a hand can still be detected: shrink a real hand photo inside a
    1280x720 frame. Full frame vs. the app's ROI crop."""
    section("detection range (hand width in px, 1280x720 frame)")
    src = cv2.imread(str(ROOT / "tests" / "data" / "tasks_victory.jpg"))
    rows = []
    for hand_px in (160, 120, 90, 70, 55, 45, 35, 28, 22):
        scale = hand_px / 150.0          # the hand spans ~150 px of the 418 px photo
        small = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame = np.full((720, 1280, 3), 120, np.uint8)
        y, x = 150, 760
        patch = small[:720 - y, :1280 - x]
        frame[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
        hits = {}
        for mode in ("full", "roi"):
            fresh = HandTracker(resource("models/hand_landmarker.task"))
            if mode == "full":
                roi = (0, 0, 1280, 720)
            else:
                cx = (x + patch.shape[1] / 2) / 1280
                roi = RoiPicker().search(1280, 720, config.DEFAULTS["zone"], (cx, 0.3))
            hits[mode] = fresh.process(frame, roi, 1.0, "any") is not None
            fresh.close()
        rows.append({"hand_px": hand_px, **hits})
        print(f"  {hand_px:4d}px  full-frame={'yes' if hits['full'] else 'NO '}  roi={'yes' if hits['roi'] else 'NO'}")
    OUT["detection_range"] = rows


def accuracy():
    """Classifier on the user's own recorded hand."""
    section("accuracy on the user's recording (tests/data/user_recording.jsonl)")
    rows = [json.loads(l) for l in open(ROOT / "tests" / "data" / "user_recording.jsonl", encoding="utf-8")]
    expect = {"open_right": "open", "open_right_far": "open", "fist_right": "fist", "thumb_right": "thumb_up",
              "pen_right": "pen", "open_left": "open"}
    res = {}
    for label, pose in expect.items():
        fr = [r for r in rows if r["label"] == label]
        hands = [r for r in fr if r["lm"]]
        ok = sum(classify(r["lm"]) == pose for r in hands)
        res[label] = {"frames": len(fr), "hand_detected_pct": round(100 * len(hands) / len(fr), 1),
                      "pose_correct_pct": round(100 * ok / max(len(hands), 1), 1)}
        print(f"  {label:15s} hand seen {res[label]['hand_detected_pct']:5.1f}%   "
              f"shape correct {res[label]['pose_correct_pct']:5.1f}%")
    seen = [r for r in rows if r["lm"]]
    hand = sum(true_hand(r["mp_label"]) == ("left" if r["label"] == "open_left" else "right") for r in seen)
    res["handedness_correct_pct"] = round(100 * hand / len(seen), 1)
    print(f"  left/right hand correct {res['handedness_correct_pct']}%")
    t = time.perf_counter()
    for r in seen:
        observe(r["lm"], "right", 1280, 720)
    res["classify_us_per_frame"] = round((time.perf_counter() - t) / len(seen) * 1e6, 1)
    print(f"  classifier cost {res['classify_us_per_frame']} us / frame")
    OUT["accuracy"] = res


def gestures():
    """Replay recorded gestures through the state machine, as the app would."""
    section("gesture replay on the user's recording")
    sys.path.insert(0, str(ROOT / "tests"))
    from test_recording import replay
    out = {}
    for label, ctx in (("flick_right", "other"), ("swipe_right", "ppt_show"), ("swipe_left", "ppt_show"),
                       ("pen_click", "other"), ("fist_right", "ppt_show")):
        _, ev = replay(["open_right", label], ctx=ctx)
        out[label] = [e for e in ev if e not in ("armed", "disarmed")]
        print(f"  {label:12s} ({ctx}): {out[label]}")
    OUT["gesture_replay"] = out


def user_model():
    """A personal model trained on the user's own recording only (what the wizard
    does with far more data), plus its leave-one-repetition-out report."""
    reps = personal.import_recording(ROOT / "tests" / "data" / "user_recording.jsonl")
    t = time.perf_counter()
    model, report = personal.train({"reps": []}, dict(config.DEFAULTS, thresholds=dict(config.DEFAULTS["thresholds"])),
                                   extra_reps=reps)
    train_s = time.perf_counter() - t
    return personal.Model(model), report, train_s


def personal_section(m, report, train_s):
    section("v2 personal model on the user's recording (leave-one-repetition-out)")
    st = report["static"]
    for g in st["after"]:
        print(f"  {g:10s} before (rules) {st['before'].get(g, 0):5.1f}%   after (personal) {st['after'][g]:5.1f}%")
    rows = [json.loads(l) for l in open(ROOT / "tests" / "data" / "user_recording.jsonl", encoding="utf-8")]
    lms = [r["lm"] for r in rows if r["lm"]]
    t = time.perf_counter()
    for lm in lms:
        m.predict(lm, 60)
    us = (time.perf_counter() - t) / len(lms) * 1e6
    print(f"  model {report['model']} (scores {report['model_scores']}), train {train_s:.1f} s, predict {us:.0f} us / frame")
    replays = {}
    for label, ctx in (("swipe_right", "ppt_show"), ("swipe_left", "ppt_show"), ("flick_right", "other"),
                       ("fist_right", "ppt_show")):
        fr = [[r["t"], r["lm"]] for r in rows if r["label"] == label]
        for name, model in (("rules", None), ("personal", m)):
            seq = personal.observations(fr, model)
            replays[f"{label}/{name}"] = personal.replay(seq, config.DEFAULTS, ctx=ctx, rearm=True)
            print(f"  {label:12s} {name:8s} ({ctx}): {replays[f'{label}/{name}']}")
    OUT["v2_personal"] = {"static": st, "model": report["model"], "scores": report["model_scores"],
                          "train_s": round(train_s, 1), "predict_us": round(us), "replays": replays}


def main():
    OUT["machine"] = {"cpu": f"{psutil.cpu_count()} logical cores", "python": sys.version.split()[0],
                      "when": time.strftime("%Y-%m-%d %H:%M")}
    tr, cam = startup()
    section("pipeline per mode (real camera, no hand in view)")
    run_mode(tr, cam, "idle_5fps_gate_only", 5, 15, False, "roi")
    run_mode(tr, cam, "active_12fps_roi", 12, 20, True, "roi")
    run_mode(tr, cam, "mouse_30fps_roi", 30, 20, True, "roi")
    run_mode(tr, cam, "active_12fps_fullframe", 12, 15, True, "full")
    m, report, train_s = user_model()
    faces = FaceFinder(resource("models/blaze_face_short_range.tflite"))
    run_mode(tr, cam, "v2_active_12fps_personal", 12, 20, True, "roi", model=m)
    run_mode(tr, cam, "v2_active_12fps_personal_lock", 12, 20, True, "roi", model=m, faces=faces)
    run_mode(tr, cam, "v2_mouse_30fps_personal_lock", 30, 20, True, "roi", model=m, faces=faces)
    faces.close()
    cam.release()
    tr.close()
    range_test()
    accuracy()
    gestures()
    personal_section(m, report, train_s)
    exe = Path(os.environ["USERPROFILE"]) / "OneDrive" / "Desktop" / "GestureControl.exe"
    OUT["exe_mb"] = round(exe.stat().st_size / 2 ** 20) if exe.exists() else None
    d = ROOT / "tools" / "benchmarks"
    d.mkdir(exist_ok=True)
    p = d / time.strftime("%Y%m%d-%H%M%S.json")
    p.write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
