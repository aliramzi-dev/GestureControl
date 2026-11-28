"""Replays the user's real recording (tools/record.py; landmark numbers only,
no images) through the classifier and the state machine."""
import collections
import copy
import json
from pathlib import Path

from gesturecontrol import config
from gesturecontrol.classifier import FIST, OPEN, PEN, POINT, THUMB_UP, VICTORY, classify, observe, true_hand
from gesturecontrol.state_machine import ARMED, MOUSE, GestureMachine

ROWS = [json.loads(l) for l in open(Path(__file__).parent / "data" / "user_recording.jsonl", encoding="utf-8")]


def frames(label):
    return [r for r in ROWS if r["label"] == label]


def share(label, pose):
    rs = [r for r in frames(label) if r["lm"]]
    return sum(classify(r["lm"]) == pose for r in rs) / len(rs)


def test_static_poses_on_user_hand():
    assert share("open_right", OPEN) > 0.95
    assert share("open_right_far", OPEN) > 0.9
    assert share("fist_right", FIST) > 0.95
    assert share("thumb_right", THUMB_UP) > 0.85
    assert share("pen_right", PEN) > 0.95
    for label in ("open_right", "fist_right", "thumb_right", "flick_right", "swipe_right", "swipe_left"):
        assert share(label, PEN) < 0.05, label
    for label in ("open_right", "fist_right", "thumb_right", "pen_right", "swipe_right", "swipe_left"):
        assert share(label, POINT) < 0.05 and share(label, VICTORY) < 0.05, label


def test_handedness_on_user_hand():
    right = collections.Counter(true_hand(r["mp_label"]) for r in frames("open_right") if r["lm"])
    left = collections.Counter(true_hand(r["mp_label"]) for r in frames("open_left") if r["lm"])
    assert right.most_common(1)[0][0] == "right" and left.most_common(1)[0][0] == "left"


def replay(labels, ctx="other", **over):
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg.update(over)
    m = GestureMachine(cfg)
    events, t_off = [], 0.0
    for label in labels:
        rs = frames(label)
        if label.startswith("open_") and len(labels) > 1:   # arm, then gesture right away
            rs = [r for r in rs if r["t"] > rs[-1]["t"] - 1.0]
        start = rs[0]["t"]
        for r in rs:
            t = t_off + r["t"] - start
            o = None
            if r["lm"]:
                o = observe(r["lm"], true_hand(r["mp_label"]), r["w"], r["h"])
                if true_hand(r["mp_label"]) != cfg["hand"]:
                    o = None
            events += [e[0] for e in m.update(t, o, ctx) if e[0] != "move"]
        t_off = t + 0.1
    return m, events


def test_user_open_palm_arms():
    m, ev = replay(["open_right"])
    assert "armed" in ev
    m, ev = replay(["open_right_far"])
    assert "armed" in ev


def test_user_swipes():
    _, ev = replay(["open_right", "swipe_right"], ctx="ppt_show")
    assert ev.count("next") >= 2 and "prev" not in ev[:2]
    _, ev = replay(["open_right", "swipe_left"], ctx="ppt_show")
    assert ev.count("prev") >= 2


def test_user_flicks_toggle():
    _, ev = replay(["open_right", "flick_right"])
    assert ev.count("toggle_fullscreen") >= 2


def test_user_pen_enters_mouse_and_clicks():
    m, ev = replay(["open_right", "pen_right", "pen_click"])
    assert "mouse_on" in ev and m.mode == MOUSE
    assert ev.count("down") >= 2 and ev.count("down") == ev.count("up") + m.mouse_down
