"""Static hand-pose classification from 21 MediaPipe landmarks.

Pure functions, no MediaPipe/OpenCV imports: feed it any (x, y) points in a
consistent pixel-like unit (y grows downward, image already mirrored).
Every threshold is a ratio of the hand size (wrist -> middle MCP), so the same
numbers work at 40 cm and at 1.5 m.
"""
import math
from dataclasses import dataclass

OPEN, FIST, THUMB_UP, PEN, POINT, VICTORY, OTHER = (
    "open", "fist", "thumb_up", "pen", "point", "victory", "other")

WRIST = 0
FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}

EXTENDED, CURLED, BENT = 1, -1, 0


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm):
    return max(dist(lm[0], lm[9]), 1e-6)


def finger_state(lm, name):
    mcp, pip, tip = FINGERS[name]
    r = dist(lm[WRIST], lm[tip]) / max(dist(lm[WRIST], lm[pip]), 1e-6)
    if r > 1.12:
        return EXTENDED
    if r < 0.98:
        return CURLED
    return BENT


def thumb_extended(lm):
    s = hand_size(lm)
    return dist(lm[4], lm[5]) / s > 0.5 and dist(lm[4], lm[17]) / s > 1.0


def true_hand(label):
    """MediaPipe 1.x labels raw frames with the real hand, so on our mirrored
    frames the label is swapped (checked on tests/data/tasks_victory.jpg)."""
    return "right" if label == "Left" else "left"


def palm_facing(lm, hand):
    """True when the palm (not the back) faces the camera.

    hand: "right"/"left" (real hand). In a mirrored image a right hand facing the
    camera has the index MCP left of the pinky MCP: z of (5-0) x (17-0) > 0.
    """
    ax, ay = lm[5][0] - lm[0][0], lm[5][1] - lm[0][1]
    bx, by = lm[17][0] - lm[0][0], lm[17][1] - lm[0][1]
    z = (ax * by - ay * bx) / hand_size(lm) ** 2
    if hand == "left":
        z = -z
    return z > 0.12


def classify(lm):
    st = {n: finger_state(lm, n) for n in FINGERS}
    four = list(st.values())
    thumb = thumb_extended(lm)

    if all(f == EXTENDED for f in four) and thumb:
        return OPEN
    if all(f == CURLED for f in four):
        # "thumb up" = thumb sticking out of a fist, in any direction: while
        # swiping left the user's thumb points sideways/down (recording), and a
        # real fist keeps the thumb tucked (thumb-index distance 0.12-0.21)
        return THUMB_UP if thumb else FIST
    # pen grip as the user actually holds it: thumb and index tips pinched,
    # index reaching out from the palm, ring and pinky folded (middle may fold).
    # A fist also pinches thumb and index, but tucks the index tip in.
    if (pinch_ratio(lm) < 0.35 and st["ring"] == CURLED and st["pinky"] == CURLED
            and dist(lm[WRIST], lm[8]) / dist(lm[WRIST], lm[5]) > 1.25):
        return PEN
    folded = st["ring"] == CURLED and st["pinky"] == CURLED
    if st["index"] == EXTENDED and st["middle"] == CURLED and folded:
        return POINT
    if st["index"] == EXTENDED and st["middle"] == EXTENDED and folded:
        return VICTORY
    return OTHER


def point_dir(lm):
    """Where the index finger points in the mirrored image: up/down/left/right.
    Mirrored, so the user's right is the image's right."""
    dx, dy = lm[8][0] - lm[5][0], lm[8][1] - lm[5][1]
    if abs(dx) > 1.3 * abs(dy):
        return "right" if dx > 0 else "left"
    return "up" if dy < 0 else "down"


def pinch_ratio(lm):
    return dist(lm[4], lm[8]) / hand_size(lm)


def anchor(lm):
    """Stable pointer point: mean of wrist and the index/middle/pinky knuckles.
    Fingertips move when clicking; the palm does not."""
    pts = [lm[i] for i in (0, 5, 9, 17)]
    return sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4


@dataclass
class Obs:
    pose: str
    palm: bool        # palm faces the camera
    x: float          # palm anchor, normalized to frame width (also the pointer source)
    y: float          # palm anchor, normalized to frame height
    size: float       # hand size, normalized to frame width
    pinch: float      # thumb-index distance / hand size
    dir: str = None   # index direction when pose is point
    conf: float = 1.0  # classifier confidence (rules: always 1)
    raw: str = None    # this frame's own shape; pose may be replaced by the N-frame filter
    thumb_down: bool = False   # dislike: thumb out and pointing down, fingers folded


def observe(lm_px, hand, frame_w, frame_h, model=None):
    """lm_px: landmarks in full-frame pixels (mirrored frame); hand: real hand.
    model: the personal model (personal.Model) or None for the generic rules."""
    ax, ay = anchor(lm_px)
    conf, d = 1.0, None
    if model is not None:
        from .personal import canon, to_pose
        label, conf = model.predict(canon(lm_px, hand), hand_size(lm_px))
        pose, d = to_pose(label)
    else:
        pose = classify(lm_px)
        d = point_dir(lm_px) if pose == POINT else None
    return Obs(pose=pose, palm=palm_facing(lm_px, hand),
               x=ax / frame_w, y=ay / frame_h, size=hand_size(lm_px) / frame_w,
               pinch=pinch_ratio(lm_px), dir=d, conf=conf, raw=pose, thumb_down=thumb_down(lm_px))


def thumb_down(lm):
    """Dislike: thumb sticking out and pointing down (mostly vertical), the four fingers
    not extended. Strict on purpose: a thumb swiped sideways is not a dislike."""
    s = hand_size(lm)
    dx, dy = lm[4][0] - lm[2][0], lm[4][1] - lm[2][1]
    return (thumb_extended(lm) and dy / s > 0.35 and abs(dy) > 1.5 * abs(dx)
            and all(finger_state(lm, n) != EXTENDED for n in FINGERS))
