"""Personal model: features, kNN/MLP with LORO, rejection, pose filter and the
threshold tuning on moving gestures - on synthetic hands and the user's recording."""
import copy
import math
from pathlib import Path

import numpy as np

from gesturecontrol import config
from gesturecontrol import personal as P
from gesturecontrol.classifier import FIST, OPEN, OTHER, POINT, observe
from test_classifier import hand

SHAPES = {"open": hand(), "fist": hand((0, 0, 0, 0), "tuck"), "thumb_up": hand((0, 0, 0, 0), "up"),
          "point_up": hand((1, 0, 0, 0), "tuck"), "victory": hand((1, 1, 0, 0), "tuck")}
NONE_SHAPES = [hand((1, 1, 1, 0), "tuck"), hand((0, 1, 1, 1), "out")]


def place(lm, cx, cy, scale, rot=0.0, noise=0.0, rng=None):
    c, s = math.cos(rot), math.sin(rot)
    out = []
    for x, y in lm:
        dx, dy = (rng.normal(0, noise, 2) if rng is not None and noise else (0, 0))
        out.append([cx + scale * (c * x - s * y) + dx, cy + scale * (s * x + c * y) + dy])
    return out


def static_reps(reps=4, frames=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g, lm in list(SHAPES.items()) + [("none", None)]:
        for k in range(reps):
            rnd, scale = ("far", 35) if k % 2 else ("near", 90)
            fr = []
            for i in range(frames):
                shape = lm if lm is not None else NONE_SHAPES[(i + k) % 2]
                fr.append([0.4 + i / 15, place(shape, 640, 330, scale, rng.normal(0, 0.12), 0.015 * scale, rng)])
            rows.append({"g": g, "round": rnd, "rep": k, "hand": "right", "src": "wizard", "frames": fr})
    return rows


def test_pose_filter_needs_n_frames_conf_and_coasts():
    f = P.PoseFilter(n=2, min_conf=0.5, coast=0.3)
    assert f(0.0, FIST) == OTHER                      # first frame: not yet
    assert f(0.1, FIST) == FIST
    assert f(0.2, OPEN) == FIST                       # one stray frame does not switch
    assert f(0.3, OPEN) == OPEN
    assert f(0.4, FIST, conf=0.2) == OPEN             # unsure frame counts as "other"
    assert f(0.5, None) is None and f(0.6, OPEN) == OPEN   # short loss keeps the count
    assert f(1.5, None) is None and f(1.6, OPEN) == OTHER  # long loss resets it


def test_model_learns_shapes_across_distance_and_rejects_unknown():
    cfg = copy.deepcopy(config.DEFAULTS)
    model, report = P.train({"reps": static_reps()}, cfg)
    after = report["static"]["after"]
    assert min(after.values()) >= 90, after
    m = P.Model(model)
    rng = np.random.default_rng(5)
    for g, lm in SHAPES.items():                      # unseen placement, a far (small) hand
        assert m.predict(place(lm, 200, 500, 30, 0.1, 0.3, rng), 30)[0] == g
    weird = hand((0, 0, 0, 1), "tuck")                # pinky only: never recorded
    assert m.predict(place(weird, 640, 330, 90), 90)[0] == P.NONE


def test_left_hand_uses_the_same_model():
    cfg = copy.deepcopy(config.DEFAULTS)
    m = P.Model(P.train({"reps": static_reps()}, cfg)[0])
    left = [(-x, y) for x, y in place(SHAPES["victory"], 0, 0, 90)]          # a mirrored hand
    o = observe([(x + 640, y + 330) for x, y in left], "left", 1280, 720, m)
    assert o.pose == "victory"


def test_observe_maps_point_labels_to_direction():
    cfg = copy.deepcopy(config.DEFAULTS)
    rows = static_reps()
    rows = [dict(r, g="point_right") if r["g"] == "point_up" else r for r in rows]
    for r in rows:                                    # turn the recorded "point" to the right
        if r["g"] == "point_right":
            r["frames"] = [[t, [[640 + (y - 330), 330 - (x - 640)] for x, y in lm]] for t, lm in r["frames"]]
    m = P.Model(P.train({"reps": rows}, cfg)[0])
    o = observe(rows[[r["g"] for r in rows].index("point_right")]["frames"][3][1], "right", 1280, 720, m)
    assert o.pose == POINT and o.dir == "right"


def test_users_own_recording_after_training():
    reps = P.import_recording(Path(__file__).parent / "data" / "user_recording.jsonl")
    model, report = P.train({"reps": []}, copy.deepcopy(config.DEFAULTS), extra_reps=reps)
    after, before = report["static"]["after"], report["static"]["before"]
    for g in ("open", "fist", "thumb_up", "pen", "none"):
        assert after[g] >= 90, (g, after)
    assert after["none"] > before["none"] + 50        # back of the hand: rules said "open"


# ---- moving gestures -------------------------------------------------------------
def track(segments, scale=70, fps=15, seed=0):
    """segments: [(seconds, shape(s), (x0, y0) -> (x1, y1) in hand sizes)] -> frames."""
    rng = np.random.default_rng(seed)
    frames, t = [], 0.0
    for secs, shapes, (a, b) in segments:
        n = max(int(secs * fps), 1)
        for i in range(n):
            k = i / max(n - 1, 1)
            x = 640 + scale * (a[0] + (b[0] - a[0]) * k)
            y = 330 + scale * (a[1] + (b[1] - a[1]) * k)
            shape = shapes[i % len(shapes)] if isinstance(shapes, tuple) else shapes
            frames.append([round(t, 3), place(shape, x, y, scale, 0.0, 0.01 * scale, rng)])
            t += 1 / fps
    return frames


def dynamic_reps(reps=4):
    O, F, TH = SHAPES["open"], SHAPES["fist"], SHAPES["thumb_up"]
    V, blur = SHAPES["victory"], (SHAPES["fist"], NONE_SHAPES[0])
    s = (0, 0)
    gens = {
        "flick": lambda d: [(0.4, O, (s, s)), (0.4, F, (s, s)), (1.2, O, (s, s))],
        "grab_down": lambda d: [(0.4, O, (s, s)), (0.4, F, (s, (0, 1.6 + d))), (1.0, F, ((0, 1.6 + d),) * 2)],
        "grab_up": lambda d: [(0.4, O, (s, s)), (0.4, F, (s, (0, -1.6 - d))), (1.0, F, ((0, -1.6 - d),) * 2)],
        "swipe_right": lambda d: [(0.4, TH, (s, s)), (0.3, blur, (s, (3 + d, 0))), (0.8, TH, ((3 + d, 0),) * 2)],
        "swipe_left": lambda d: [(0.4, TH, (s, s)), (0.3, blur, (s, (-3 - d, 0))), (0.8, TH, ((-3 - d, 0),) * 2)],
        "scroll_up": lambda d: [(0.7, V, (s, s)), (0.8, V, (s, (0, -1.8 - d))), (0.6, V, ((0, -1.8 - d),) * 2)],
        "scroll_down": lambda d: [(0.7, V, (s, s)), (0.8, V, (s, (0, 1.8 + d))), (0.6, V, ((0, 1.8 + d),) * 2)],
    }
    rows = []
    for g, gen in gens.items():
        for k in range(reps):
            rows.append({"g": g, "round": "near", "rep": k, "hand": "right", "src": "wizard",
                         "frames": track(gen(0.2 * k), seed=k)})
    neg = track([(2.0, tuple(NONE_SHAPES), ((-1, 0), (1, 0.5))), (2.0, tuple(NONE_SHAPES), ((1, 0.5), (-1, -0.5)))], seed=9)
    rows.append({"g": "none", "round": "near", "rep": 0, "hand": "right", "src": "wizard", "frames": neg})
    return rows


def test_moving_gestures_tuned_and_validated_per_repetition():
    cfg = copy.deepcopy(config.DEFAULTS)
    model, report = P.train({"reps": static_reps() + dynamic_reps()}, cfg)
    dyn = report["dynamic"]
    assert min(dyn["after"].values()) >= 75, dyn["after"]
    assert set(model["thresholds"]) == set(P.TUNE)
    assert dyn["fp_count"] == 0
    for g, row in dyn["confusion"].items():          # rows = performed gesture, counts add up
        assert sum(row.values()) == 4, g


def test_users_real_swipes_and_flicks_survive_the_personal_model():
    """Regression: a model trained on the user's still poses once rejected every
    motion-blurred frame (0 swipes, 0 flicks), and the N-frame filter opened the
    swipe session after the swipe was already over (a wrong 'next' instead)."""
    import json
    path = Path(__file__).parent / "data" / "user_recording.jsonl"
    m = P.Model(P.train({"reps": []}, copy.deepcopy(config.DEFAULTS), extra_reps=P.import_recording(path))[0])
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]

    def fired(label, ctx):
        return P.replay(P.observations([[r["t"], r["lm"]] for r in rows if r["label"] == label], m),
                        config.DEFAULTS, ctx=ctx, rearm=True)
    right, left = fired("swipe_right", "ppt_show"), fired("swipe_left", "ppt_show")
    assert right.count("next") >= 2 and "prev" not in right
    assert left.count("prev") >= 2 and "next" not in left
    assert fired("flick_right", "other").count("toggle_fullscreen") >= 3


def test_side_point_hold_survives_flicker_between_point_and_other_frames():
    """Regression (user's log, 13:59:04): a 1.7 s point fired nothing, because
    frames the filter still called "point" had no direction and restarted the hold."""
    from gesturecontrol.classifier import OTHER, Obs
    from gesturecontrol.state_machine import ARMED, GestureMachine
    m = GestureMachine(copy.deepcopy(config.DEFAULTS))
    m.mode = ARMED
    m.extend(0.0)
    flt, fired = P.PoseFilter(), []
    for i in range(20):                                   # 1.7 s at 12 fps
        t = i / 12
        raw = (POINT, "right") if i % 3 else (OTHER, None)  # every third frame unsure
        o = Obs(pose=raw[0], palm=True, x=0.5, y=0.3, size=0.05, pinch=1.0, dir=raw[1], raw=raw[0])
        fired += [e[0] for e in m.update(t, P.apply_filter(flt, t, o), "ppt_show")]
    assert "point_next" in fired
