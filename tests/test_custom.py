"""The user's own movement gestures (custom.py) and the calibration sanity check."""
from gesturecontrol import camsetup, custom


def movement(dx, dy, t0=0.0, pose0="open", pose1="open", blur="none", hand=50.0, fps=15, still=0.6, move=0.5):
    """Still hand, a movement of (dx, dy) hand sizes, still again. Shapes drop to `blur`
    while moving, like on the phone camera."""
    out, t, x, y = [], t0, 600.0, 400.0
    for _ in range(int(still * fps)):
        out.append((t, x, y, hand, pose0))
        t += 1 / fps
    n = int(move * fps)
    for k in range(1, n + 1):
        out.append((t, x + dx * hand * k / n, y + dy * hand * k / n, hand, blur))
        t += 1 / fps
    x, y = x + dx * hand, y + dy * hand
    for _ in range(int(still * fps)):
        out.append((t, x, y, hand, pose1))
        t += 1 / fps
    return out


def moves_of(frames):
    return [custom.describe(frames, i0, i1) for i0, i1 in custom.segments(frames)]


def test_segments_ignore_jitter_and_find_each_movement():
    still = [(k / 15, 600 + (k % 2) * 3, 400, 50, "open") for k in range(30)]       # 0.06 hand-size jitter
    assert custom.segments(still) == []
    back = [(t, x + 200, y, s, p) for t, x, y, s, p in movement(-4, 0, t0=2.0)]   # starts where the first ended
    fr = movement(4, 0) + back
    ms = moves_of(fr)
    assert len(ms) == 2
    assert ms[0]["path"][-1][0] > 3 and ms[1]["path"][-1][0] < -3
    assert ms[0]["start"] == "open" and ms[0]["end"] == "open"


def test_templates_tell_directions_and_shapes_apart():
    right = custom.build("right", [m for k in range(3) for m in moves_of(movement(4 + k * 0.3, 0.2 * k))])
    down = custom.build("down", [m for k in range(3) for m in moves_of(movement(0.2 * k, 3.5 + k * 0.3))])
    grab = custom.build("grab", [m for k in range(3) for m in moves_of(
        movement(0.1 * k, 3.5, pose0="open", pose1="fist"))])
    assert right["start"] == "open" and grab["end"] == "fist"
    tpl = [right, down, grab]
    assert custom.classify(moves_of(movement(4.2, 0.3))[0], tpl)[0] == "right"
    assert custom.classify(moves_of(movement(-4, 0))[0], tpl)[0] is None         # never taught: nothing
    assert custom.classify(moves_of(movement(0, 3.6, pose1="fist"))[0], tpl)[0] == "grab"
    assert custom.classify(moves_of(movement(0, 3.6, pose1="open"))[0], tpl)[0] == "down"


def test_matcher_fires_once_after_the_hand_settles():
    tpl = custom.build("right", [m for k in range(3) for m in moves_of(movement(4 + 0.2 * k, 0))])
    mt = custom.Matcher([tpl])
    fired = [(t, mt.update(t, x, y, s, p)) for t, x, y, s, p in movement(4.1, 0.1, still=1.0)]
    names = [(t, n) for t, n in fired if n]
    assert len(names) == 1 and names[0][1] == "right"
    t_end_move = 1.0 + 0.5
    assert t_end_move + custom.SETTLE_S - 0.1 <= names[0][0] <= t_end_move + custom.SETTLE_S + 0.2
    assert custom.Matcher([]).update(0, 1, 1, 1, "open") is None


def test_save_and_load(tmp_path):
    custom.save(tmp_path, {"a": {"mean": [[0, 0]] * custom.N, "thr": 1}})
    assert custom.load(tmp_path)["a"]["thr"] == 1 and custom.load(tmp_path / "x") == {}


MONS = [{"rect": (0, 0, 1920, 1080), "dpi": 120}, {"rect": (0, -1080, 1920, 0), "dpi": 96}]


def test_calibration_rejects_a_hand_that_did_not_move_and_accepts_a_good_one():
    dst = [(x, y) for y in (-864, -108, 864) for x in (192, 960, 1728)]
    bunched = [(0.5 + (i % 3) * 0.01, 0.4 + (i // 3) * 0.01) for i in range(9)]   # pointing with a finger only
    assert "barely moved" in camsetup.calib_problem(bunched, dst, MONS)
    good = [(0.3 + (i % 3) * 0.2 + 0.004 * (i % 2), 0.2 + (i // 3) * 0.25) for i in range(9)]
    assert camsetup.calib_problem(good, dst, MONS) == ""
