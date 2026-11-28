"""Teach the user's own movement gestures from the phone camera (landmarks only, no images).

    .venv\\Scripts\\python tools\\teach.py record [seconds]
        beeps, records the hand for `seconds` (do the movement 3 times, pausing between),
        beeps again, prints what was seen and what the app does with it today.
    .venv\\Scripts\\python tools\\teach.py save NAME REC.json ACTION [ACTION ...]
        builds the template and writes custom_gestures.json + actions.json into tools/teach_out/
        (then copy both into the camera profile / %APPDATA%\\GestureControl: Store Python's
        writes to AppData are virtualized). ACTION: CTX=keys:CONTROL+L | CTX=window:minimize |
        CTX=fullscreen ...  with CTX = * | ppt_show | ppt_edit | notes | other

Close GestureControl.exe first: the phone sends to one reader at a time.
"""
import collections
import copy
import json
import os
import subprocess
import sys
import threading
import time
import winsound
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gesturecontrol import config, context, custom, personal  # noqa: E402
from gesturecontrol.app import resource  # noqa: E402
from gesturecontrol.classifier import FINGERS, Obs, classify, finger_state, observe, thumb_extended  # noqa: E402
from gesturecontrol.phone import DeviceWatcher, PhoneCamera, orient  # noqa: E402
from gesturecontrol.state_machine import ARMED, GestureMachine  # noqa: E402
from gesturecontrol.vision import HandTracker, RoiPicker  # noqa: E402

OUT = ROOT / "tools" / "teach_out"
REAL = Path(os.environ["APPDATA"]) / "GestureControl"
FA_POSE = {"open": "open palm", "fist": "fist", "thumb_up": "thumbs up", "pen": "pen", "point": "pointing", "victory": "V",
           None: "unknown"}


def phone():
    st = []
    DeviceWatcher(lambda *a: st.append(a)).poll()
    if not st or st[-1][0] != "ready":
        sys.exit(f"phone not ready: {st[-1] if st else None}")
    return st[-1][1]


def record(secs):
    serial = phone()
    folder = personal.camera_dir(f"phone-{serial}")
    cam_cfg = personal.load_camera(folder)
    model = personal.load_model(folder)
    cfg = config.load()
    # the exe's real config.json: Store Python sees a virtualized copy of %APPDATA%
    real = subprocess.run(["powershell", "-NoProfile", "-Command", f"Get-Content -Raw '{REAL / 'config.json'}'"],
                          capture_output=True, text=True, encoding="utf-8").stdout
    try:
        cfg.update({k: v for k, v in json.loads(real).items() if k.startswith("phone_")})
    except ValueError:
        pass
    cam = PhoneCamera(serial, "phone", cfg)
    for _ in range(10):
        if cam.open():
            break
        time.sleep(0.5)
    tr = HandTracker(resource("models/hand_landmarker.task"))
    picker = RoiPicker()
    frames, last, n, w, h = [], None, 0, 0, 0
    # wait (up to 30 s) until a hand is in view for half a second, then beep and record
    run, wait0 = 0, time.monotonic()
    while run < 15 and time.monotonic() - wait0 < 30:
        f = cam.read()
        if f is None:
            continue
        if not cam_cfg.get("mirror"):
            f = cv2.flip(orient(f, cam_cfg.get("rotate", 0)), 1)
        hh, ww = f.shape[:2]
        tiles = [picker.search(ww, hh, [0, 0, 1, 1], None) for _ in range(3)]
        run = run + 1 if any(tr.process(f, r, time.monotonic(), "any") for r in tiles) else 0
    print(f"hand in view after {time.monotonic() - wait0:.1f} s" if run >= 15 else "no hand in 30 s, recording anyway")
    threading.Thread(target=winsound.Beep, args=(1046, 300)).start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        f = cam.read()
        if f is None:
            continue
        n += 1
        if cam_cfg.get("rotate"):
            f = orient(f, cam_cfg["rotate"])
        if not cam_cfg.get("mirror"):
            f = cv2.flip(f, 1)                       # the engine's mirror view
        h, w = f.shape[:2]
        t = time.monotonic() - t0
        roi = picker.follow(w, h, *last, grow=1.5) if last else picker.search(w, h, [0, 0, 1, 1], None)
        res = tr.process(f, roi, time.monotonic(), "any")
        if res is None:
            last = None
            frames.append([round(t, 3), None, None, None, None])
            continue
        o = observe(res[0], res[1], w, h, model)
        last = (o.x * w, o.y * h, o.size * w)
        frames.append([round(t, 3), round(o.x * w, 1), round(o.y * h, 1), round(o.size * w, 1), o.raw or o.pose,
                       round(o.x, 4), round(o.y, 4), round(o.size, 4), bool(o.palm), round(o.pinch, 3),
                       [[round(a, 1), round(b, 1)] for a, b in res[0]], res[1]])
    winsound.Beep(523, 250)
    cam.release()
    tr.close()
    OUT.mkdir(exist_ok=True)
    path = OUT / time.strftime("rec-%H%M%S.json")
    path.write_text(json.dumps({"serial": serial, "w": w, "h": h, "frames": frames}), encoding="utf-8")
    summary(frames, folder, cfg, n / secs)
    print("saved", path)


def direction(p):
    dx, dy = p[-1]
    horiz = "right" if dx > 0 else "left"           # mirror view: image right = the user's right
    vert = "down" if dy > 0 else "up"
    if abs(dx) > 2 * abs(dy):
        return f"horizontal {horiz} ({abs(dx):.1f} hand sizes)"
    if abs(dy) > 2 * abs(dx):
        return f"vertical {vert} ({abs(dy):.1f} hand sizes)"
    return f"diagonal {horiz} and {vert} ({dx:+.1f}, {dy:+.1f})"


def summary(frames, folder, cfg, fps):
    seen = [f for f in frames if f[1] is not None]
    print(f"camera fps {fps:.0f}; hand seen in {len(seen)}/{len(frames)} frames; "
          f"hand size ~{sum(f[3] for f in seen) / max(len(seen), 1):.0f} px")
    fr = [tuple(f[:5]) for f in seen]
    segs = custom.segments(fr)
    templates = list(custom.load(OUT).values()) or list(custom.load(folder).values())
    print(f"movements found: {len(segs)}")
    for k, (i0, i1) in enumerate(segs, 1):
        m = custom.describe(fr, i0, i1)
        match = ""
        if templates:
            name, d = custom.classify(m, templates)
            match = f"  custom match: {name} ({d:.2f})"
        print(f"  #{k}: {m['dur']}s  {direction(m['path'])}  before: {FA_POSE.get(m['start'], m['start'])}  "
              f"after: {FA_POSE.get(m['end'], m['end'])}{match}")
    # what today's built-in gestures do with it, the user kept armed, in a slide show
    m = GestureMachine(copy.deepcopy(cfg))
    model = personal.load_model(folder)
    if model is not None:
        m.cfg["thresholds"].update(model.thresholds)
        m.cfg.update(model.directions)
    m.mode, fired = ARMED, []
    for f in frames:
        if m.mode == ARMED:
            m.extend(f[0])
        o = None if f[1] is None else Obs(pose=f[4] or "other", palm=f[8], x=f[5], y=f[6], size=f[7], pinch=f[9])
        fired += [i[0] for i in m.update(f[0], o, "ppt_show") if i[0] not in ("move", "wheel")]
    print("built-in gestures fired (kept armed, slide show):", fired or "nothing")


def shape(name, rec, t0=0.0, t1=1e9):
    """`teach.py shape NAME REC.json`: add the still hand shape held during a recording to the
    personal model as class NAME and retrain (shapes, then the movement thresholds, as the
    wizard does). Writes model.json, recordings.json, report.json to tools/teach_out/."""
    data = json.loads(Path(rec).read_text(encoding="utf-8"))
    fr = [f for f in data["frames"] if f[1] is not None and len(f) > 10 and t0 <= f[0] <= t1]
    # keep only the shape that was held: frames whose finger states match the most common ones
    # (going in and out of the shape passes through open hand / fist, which must not be learned as it)
    if name in ("open", "fist"):                       # the generic rules know these shapes exactly
        fr = [f for f in fr if classify(f[10]) == name]
        held = name
    else:
        sig = [tuple(finger_state(f[10], n) for n in FINGERS) + (thumb_extended(f[10]),) for f in fr]
        held = collections.Counter(sig).most_common(1)[0][0] if sig else None
        fr = [f for f, g in zip(fr, sig) if g == held]
    if len(fr) > 300:                                  # do not let one long recording swamp the wizard's samples
        fr = fr[::len(fr) // 300 + 1]
    print(f"held shape (index, middle, ring, pinky, thumb out): {held}; {len(fr)} frames")
    if len(fr) < 40:
        sys.exit(f"only {len(fr)} frames with a hand: record again")
    folder = personal.camera_dir(f"phone-{data['serial']}")
    ds = personal.load_dataset(OUT / "recordings.json" if (OUT / "recordings.json").exists()
                               else folder / "recordings.json")
    tag = Path(rec).name                               # re-teaching from the same recording replaces it
    ds["reps"] = [r for r in ds["reps"] if not (r["g"] == name and r.get("rec") == tag)]
    k = len(fr) // 5                                  # 5 pseudo repetitions for leave-one-out scoring
    for i in range(5):
        part = fr[i * k:(i + 1) * k]
        ds["reps"].append({"g": name, "round": "near", "rep": 100 + i, "hand": part[0][11], "src": "custom", "rec": tag,
                           "static_all": True, "frames": [[f[0], f[10], None] for f in part]})
    model, report = personal.train(ds, config.load(), progress=lambda m: None)
    OUT.mkdir(exist_ok=True)
    personal.save_json(ds, OUT / "recordings.json")
    personal.save_model(model, report, OUT)
    print("shape accuracy after retraining:", {c: round(v, 1) for c, v in report["static"]["after"].items()})
    conf = report["static"]["confusion"]
    print(f"'{name}' frames recognized as:", {c: n for c, n in conf.get(name, {}).items() if n})
    print(f"other shapes taken for '{name}':", {c: row.get(name) for c, row in conf.items()
                                               if c != name and row.get(name)})


def parse_action(spec):
    ctx, _, act = spec.partition("=")
    kind, _, arg = act.partition(":")
    if kind == "keys":
        return ctx, ["keys", *arg.upper().split("+")]
    if kind == "window":
        return ctx, ["window", arg]
    return ctx, [kind]


def save(name, rec, actions):
    data = json.loads(Path(rec).read_text(encoding="utf-8"))
    fr = [tuple(f[:5]) for f in data["frames"] if f[1] is not None]
    moves = [custom.describe(fr, i0, i1) for i0, i1 in custom.segments(fr)]
    if len(moves) < 2:
        sys.exit(f"only {len(moves)} movement(s) in {rec}: record again")
    folder = personal.camera_dir(f"phone-{data['serial']}")
    table = custom.load(OUT) or custom.load(folder)
    table[name] = custom.build(name, moves)
    custom.save(OUT, table)
    src = OUT / "actions.json" if (OUT / "actions.json").exists() else REAL / "actions.json"
    acts = json.loads(src.read_text(encoding="utf-8"))
    entry = {}
    for spec in actions:
        ctx, a = parse_action(spec)
        entry.setdefault(ctx, []).append(a)
    for ctx, a in entry.items():
        if not context._valid(a):
            sys.exit(f"bad action for {ctx}: {a}")
    entry.setdefault("*", [])
    acts["custom:" + name] = entry
    (OUT / "actions.json").write_text(json.dumps(acts, ensure_ascii=False, indent=2), encoding="utf-8")
    t = table[name]
    print(f"template {name}: {t['reps']} reps, threshold {t['thr']}, before={t['start']} after={t['end']}; "
          f"actions {entry}")
    for k, m in enumerate(moves, 1):
        print(f"  rep {k}: distance to template {custom.dist(m['path'], t['mean']):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(float(sys.argv[2]) if len(sys.argv) > 2 else 9)
    elif sys.argv[1] == "shape":
        shape(sys.argv[2], sys.argv[3], *map(float, sys.argv[4:6]))
    elif sys.argv[1] == "save":
        save(sys.argv[2], sys.argv[3], sys.argv[4:])
