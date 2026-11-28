"""The user's own movement gestures, learned from their repetitions (tools/teach.py).

A movement is found by speed (the palm moving faster than SPEED hand sizes / s), so it
does not depend on recognizing the hand shape while it moves: on a phone camera the
moving hand is blurred and per-frame shapes drop out. A gesture is then its palm path
(N points in hand sizes, relative to where it started) plus the shape just before and
just after the movement. Live, the last finished movement is compared with every
template; the nearest one under its threshold fires "custom:<name>".
"""
import collections
import json
import logging
import math
from pathlib import Path

log = logging.getLogger("gc.custom")

N = 12                  # path points per movement
SPEED = 1.2             # hand sizes / s: faster = moving
GAP_S = 0.15            # a slower moment this short does not split a movement
MIN_S, MAX_S = 0.15, 2.0
MIN_TRAVEL = 0.8        # hand sizes between start and end
POSE_S = 0.4            # look this long before / after the movement for the hand shape
SETTLE_S = 0.3          # evaluate once the hand has been slow this long
COOLDOWN_S = 0.8


def segments(frames):
    """frames: [(t, x_px, y_px, size_px, pose)] -> [(i0, i1)] index ranges of movements."""
    out, run, last_fast = [], None, None
    for i in range(1, len(frames)):
        t0, x0, y0, s0, _ = frames[i - 1]
        t1, x1, y1, s1, _ = frames[i]
        dt = max(t1 - t0, 1e-3)
        if math.hypot(x1 - x0, y1 - y0) / max((s0 + s1) / 2, 1e-6) / dt > SPEED:
            if run is None or t0 - frames[last_fast][0] > GAP_S:
                if run is not None:
                    out.append((run, last_fast))
                run = i - 1
            last_fast = i
    if run is not None:
        out.append((run, last_fast))
    keep = []
    for i0, i1 in out:
        dur = frames[i1][0] - frames[i0][0]
        s = sum(f[3] for f in frames[i0:i1 + 1]) / (i1 - i0 + 1)
        travel = math.hypot(frames[i1][1] - frames[i0][1], frames[i1][2] - frames[i0][2]) / max(s, 1e-6)
        if MIN_S <= dur <= MAX_S and travel >= MIN_TRAVEL:
            keep.append((i0, i1))
    return keep


def path(frames, i0, i1):
    """N points of the palm path in hand sizes, first point at (0, 0), image y down."""
    seg = frames[i0:i1 + 1]
    s = sum(f[3] for f in seg) / len(seg)
    ta, tb = seg[0][0], seg[-1][0]
    out, j = [], 0
    for k in range(N):
        t = ta + (tb - ta) * k / (N - 1)
        while j < len(seg) - 2 and seg[j + 1][0] < t:
            j += 1
        a, b = seg[j], seg[min(j + 1, len(seg) - 1)]
        w = 0.0 if b[0] == a[0] else min(max((t - a[0]) / (b[0] - a[0]), 0.0), 1.0)
        out.append(((a[1] + (b[1] - a[1]) * w - seg[0][1]) / s, (a[2] + (b[2] - a[2]) * w - seg[0][2]) / s))
    return out


def pose_near(frames, t_from, t_to):
    """Most common recognized shape in a time window (None when nothing was recognized)."""
    c = collections.Counter(f[4] for f in frames if t_from <= f[0] <= t_to and f[4] not in (None, "none", "other"))
    return c.most_common(1)[0][0] if c else None


def describe(frames, i0, i1):
    """One movement -> its path and the shapes around it."""
    t0, t1 = frames[i0][0], frames[i1][0]
    return {"path": path(frames, i0, i1), "dur": round(t1 - t0, 2),
            "start": pose_near(frames, t0 - POSE_S, t0 + 0.05), "end": pose_near(frames, t1 - 0.05, t1 + POSE_S)}


def dist(a, b):
    return sum(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(a, b)) / len(a)


def build(name, moves):
    """Template from the user's repetitions (each a describe() result)."""
    paths = [m["path"] for m in moves]
    mean = [(sum(p[k][0] for p in paths) / len(paths), sum(p[k][1] for p in paths) / len(paths)) for k in range(N)]
    spread = max((dist(p, mean) for p in paths), default=0.0)

    def agreed(key):
        pose, n = collections.Counter(m[key] for m in moves).most_common(1)[0]
        return pose if pose is not None and n >= max(2, math.ceil(len(moves) * 2 / 3)) else None
    return {"name": name, "mean": mean, "reps": len(moves), "start": agreed("start"), "end": agreed("end"),
            "thr": round(max(0.7, 1.6 * spread), 2)}


def classify(move, templates, margin=0.85):
    """(name, distance) of the matching template, or (None, nearest distance)."""
    best, best_d, second = None, 1e9, 1e9
    for t in templates:
        if t["start"] and move["start"] and t["start"] != move["start"]:
            continue
        if t["end"] and move["end"] and t["end"] != move["end"]:
            continue
        d = dist(move["path"], t["mean"])
        if d < best_d:
            best, best_d, second = t, d, best_d
        elif d < second:
            second = d
    if best is None or best_d > best["thr"] or best_d > second * margin:   # too far, or two look alike
        return None, best_d
    return best["name"], best_d


class Matcher:
    """Live: feed every frame while armed; returns a template name when one fires."""

    def __init__(self, templates):
        self.templates = list(templates)
        self.buf = collections.deque()
        self.done_until = -1e9          # end time of the last movement already judged
        self.cool = -1e9

    def reset(self):
        self.buf.clear()

    def update(self, t, x, y, size, pose):
        if not self.templates:
            return None
        if x is not None:
            self.buf.append((t, x, y, size, pose))
        while self.buf and t - self.buf[0][0] > 3.0:
            self.buf.popleft()
        frames = list(self.buf)
        segs = segments(frames)
        if not segs:
            return None
        i0, i1 = segs[-1]
        t_end = frames[i1][0]
        if t_end <= self.done_until or t - t_end < SETTLE_S:
            return None
        self.done_until = t_end
        move = describe(frames, i0, i1)
        name, d = classify(move, self.templates)
        log.info("movement %.2fs start=%s end=%s -> %s (%.2f)", move["dur"], move["start"], move["end"], name, d)
        if name is None or t < self.cool:
            return None
        self.cool = t + COOLDOWN_S
        return name


def load(folder):
    try:
        return json.loads((Path(folder) / "custom_gestures.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(folder, table):
    p = Path(folder) / "custom_gestures.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
