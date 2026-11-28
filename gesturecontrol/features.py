"""Numeric hand-shape features for the personal model (pure numpy).

Input: 21 MediaPipe landmarks as (x, y) pixels of the mirrored frame. Every
length is divided by the hand size (wrist -> middle MCP), so a hand at 50 cm
and at 1.5 m gives the same numbers.
"""
import math

import numpy as np

# bones per finger, from the wrist out: thumb uses CMC(1), the others their MCP
CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
TIPS = (4, 8, 12, 16, 20)
NAMES = ([f"bend_{f}_{j}" for f in "TIMRP" for j in range(3)]
         + [f"tip_{f}" for f in "TIMRP"]
         + ["gap_TI", "gap_IM", "gap_MR", "gap_RP", "thumb_IMCP", "thumb_PMCP"]
         + ["axis_c", "axis_s", "index_c", "index_s", "index_rel_c", "index_rel_s", "palm_z"])
DIM = len(NAMES)


def _angle(v):
    return math.atan2(v[1], v[0])


def shape(lm):
    """Feature vector (len DIM) of one hand."""
    p = np.asarray(lm, float)
    s = max(float(np.hypot(*(p[9] - p[0]))), 1e-6)
    q = (p - p[0]) / s
    out = []
    for c in CHAINS:                                   # 3 bend angles per finger, 0 = straight
        for a, b, d in zip(c, c[1:], c[2:]):
            u, v = q[b] - q[a], q[d] - q[b]
            nu, nv = np.hypot(*u), np.hypot(*v)
            cos = float(u @ v / max(nu * nv, 1e-9))
            out.append(math.acos(min(max(cos, -1.0), 1.0)) / math.pi)
    out += [float(np.hypot(*q[t])) for t in TIPS]
    out += [float(np.hypot(*(q[a] - q[b]))) for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]
    out += [float(np.hypot(*(q[4] - q[5]))), float(np.hypot(*(q[4] - q[17])))]
    axis = _angle(q[9])
    index = _angle(q[8] - q[5])                         # MCP -> TIP of the index
    rel = index - axis                                  # ... relative to the wrist axis
    out += [math.cos(axis), math.sin(axis), math.cos(index), math.sin(index), math.cos(rel), math.sin(rel)]
    a, b = q[5], q[17]
    out.append(float(a[0] * b[1] - a[1] * b[0]))       # >0: right palm faces the camera
    return np.array(out, float)
