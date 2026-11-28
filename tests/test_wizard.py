"""Training wizard session (no Tk): steps, countdown, repetitions, rounds,
negative recording, enrollment and what ends up in the dataset."""
import json

from gesturecontrol import personal as P
from gesturecontrol import wizard as W
from test_classifier import hand


def lm_px(cx=640, cy=330, s=80, shape=None):
    return [(cx + s * x, cy + s * y) for x, y in (shape or hand())]


def run(session, seconds, t, fps=15, hands=True, face=(600, 60, 680, 150), sig=None):
    """Advance the clock, feeding engine-like frames."""
    end = t + seconds
    while t < end:
        session.feed({"t": t, "w": 1280, "h": 720, "hands": [(lm_px(), "right")] if hands else [],
                      "faces": [face + (0.9,)] if face else [], "sig": sig})
        session.tick(t)
        t += 1 / fps
    return t


def test_plan_order():
    steps = W.plan(["open", "flick"])
    assert steps == [("enroll", None), ("open", "near"), ("flick", "near"), ("negative", "near"),
                     ("move", "far"), ("open", "far"), ("flick", "far")]
    assert W.plan(["fist"], enroll=False, negative=False) == [("fist", "near"), ("move", "far"), ("fist", "far")]
    assert W.plan([], negative=False, rounds=()) == [("enroll", None)]
    assert set(W.ORDER) == set(P.STATIC + P.DYNAMIC) == set(W.GESTURES)


def test_session_records_reps_rounds_and_waits_to_move_back():
    s = W.Session(W.plan(["open", "flick"], enroll=False, negative=False), reps=3)
    t = 0.0
    s.start(t)
    assert s.phase == "countdown"
    t = run(s, W.COUNTDOWN_S - 0.1, t)
    assert s.phase == "countdown" and not s.out              # nothing recorded during the countdown
    t = run(s, 3 * (W.REP_S[True] + W.REST_S) + 3 + 3 * (W.PREP_S + W.REP_S[False] + 0.3) + 0.5, t)
    assert s.phase == "wait" and s.step == ("move", "far")
    assert [(r["g"], r["round"], r["rep"]) for r in s.out] == [
        ("open", "near", 0), ("open", "near", 1), ("open", "near", 2),
        ("flick", "near", 0), ("flick", "near", 1), ("flick", "near", 2)]
    t = run(s, 5, t)
    assert s.phase == "wait"                                  # waits for the user
    s.go(t)
    t = run(s, 40, t)
    assert s.phase == "done"
    far = [r for r in s.out if r["round"] == "far"]
    assert [r["rep"] for r in far if r["g"] == "open"] == [3, 4, 5]   # far reps continue the numbering
    ev = s.events
    assert ev.count("beep_start") == ev.count("beep_end") == 12 and ev[-1] == "done"
    assert ev.count("beep_ready") == 6                        # "get ready" before every moving rep
    rep = s.out[0]
    assert 20 <= len(rep["frames"]) <= 26                     # 1.6 s at 15 fps
    t0, lm, face = rep["frames"][0]
    assert t0 < 0.1 and len(lm) == 21 and face == [600, 60, 680, 150]
    json.dumps(s.out)                                         # plain numbers only


def test_negative_is_cut_into_pieces_and_enroll_keeps_signatures():
    s = W.Session([("enroll", None), ("negative", "near")], negative_s=10)
    t = 0.0
    s.start(t)
    t = run(s, W.COUNTDOWN_S + W.ENROLL_S + 0.2, t, sig={"torso": [0.1] * 4, "head": [0.2] * 4})
    assert len(s.sigs) >= 70 and not s.out
    t = run(s, W.COUNTDOWN_S + 10.5, t, hands=False)
    assert s.phase == "done"
    assert [r["g"] for r in s.out] == ["none"] * 4             # 10 s in 3 s pieces
    assert [r["rep"] for r in s.out] == [0, 1, 2, 3]
    assert all(f[1] is None for r in s.out for f in r["frames"])


def test_skip_and_hand_stats():
    s = W.Session(W.plan(["open", "fist"], enroll=False, negative=False, rounds=("near",)), reps=2)
    s.start(0.0)
    s.skip(0.5)
    assert s.step == ("fist", "near")
    run(s, 10, 0.5)
    assert s.phase == "done" and {r["g"] for r in s.out} == {"fist"}
    assert len(s.hand_stats) > 20 and all(d > 0 and r > 0 for d, r in s.hand_stats)


def test_merge_replaces_only_rerecorded_wizard_rows():
    ds = {"reps": [{"g": "open", "src": "wizard", "rep": 0}, {"g": "open", "src": "import", "rep": 0},
                   {"g": "fist", "src": "wizard", "rep": 0}]}
    out = W.merge(ds, [{"g": "open", "src": "wizard", "rep": 7}])
    assert sorted((r["g"], r["src"], r["rep"]) for r in out["reps"]) == [
        ("fist", "wizard", 0), ("open", "import", 0), ("open", "wizard", 7)]


def test_persian_digits():
    assert W.fa(12) == "12" and W.fa("1.5") == "1.5" and W.pct(93.4) == "93%"


def test_moving_reps_keep_the_get_ready_frames_before_now():
    s = W.Session([("flick", "near")], reps=1)
    s.start(0.0)
    run(s, W.COUNTDOWN_S + W.PREP_S + W.REP_S[False] + 0.5, 0.0)
    times = [f[0] for f in s.out[0]["frames"]]
    assert times[0] < -1.2 and times[-1] > 2.2                 # pre-roll + the window after "now!"
