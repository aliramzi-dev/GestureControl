"""Classifier on synthetic landmarks: a right hand, mirrored image, hand size 1."""
from gesturecontrol import classifier as C

MCP = {"index": (-0.35, -0.95), "middle": (0.0, -1.0), "ring": (0.3, -0.95), "pinky": (0.55, -0.85)}


def finger(mcp, extended):
    x, y = mcp
    n = (x ** 2 + y ** 2) ** 0.5
    ux, uy = x / n, y / n
    if extended:
        return [mcp, (x + ux * .4, y + uy * .4), (x + ux * .65, y + uy * .65), (x + ux * .85, y + uy * .85)]
    # folded: PIP sticks out, tip comes back toward the palm
    return [mcp, (x + ux * .3, y + uy * .3), (x + ux * .15, y + uy * .1), (x * .9, y * .75)]


def hand(fingers=(1, 1, 1, 1), thumb="out", mirror=False):
    th = {"out": [(-.3, -.2), (-.55, -.4), (-.75, -.6), (-1.0, -.75)],
          "tuck": [(-.3, -.2), (-.4, -.45), (-.3, -.65), (-.1, -.7)],
          "up": [(-.3, -.2), (-.45, -.5), (-.6, -1.0), (-.7, -1.5)]}[thumb]
    lm = [(0.0, 0.0)] + th
    for name, ext in zip(MCP, fingers):
        lm += finger(MCP[name], ext)
    if mirror:  # the back of the hand: flip x
        lm = [(-x, y) for x, y in lm]
    return lm


def pen():
    lm = hand((0, 0, 0, 0), "tuck")
    lm[4] = (-0.35, -1.5)                                   # thumb tip
    lm[6], lm[8] = (-0.33, -1.3), (-0.25, -1.55)           # index pip / tip
    lm[10], lm[12] = (-0.05, -1.35), (-0.1, -1.6)          # middle pip / tip
    return lm


def test_poses():
    assert C.classify(hand()) == C.OPEN
    assert C.classify(hand((0, 0, 0, 0), "tuck")) == C.FIST
    assert C.classify(hand((0, 0, 0, 0), "up")) == C.THUMB_UP
    assert C.classify(pen()) == C.PEN
    assert C.classify(hand((1, 1, 0, 0), "tuck")) == C.VICTORY
    assert C.classify(hand((1, 0, 0, 0), "tuck")) == C.POINT
    assert C.classify(hand((1, 1, 1, 0), "tuck")) == C.OTHER   # three fingers


def test_fist_is_not_pen():
    # a fist also has thumb/index/middle tips close together
    assert C.classify(hand((0, 0, 0, 0), "tuck")) != C.PEN


def test_scale_and_translation_invariant():
    for lm, pose in ((hand(), C.OPEN), (pen(), C.PEN), (hand((0, 0, 0, 0), "up"), C.THUMB_UP)):
        moved = [(500 + x * 37, 200 + y * 37) for x, y in lm]   # ~37 px hand at 1.5 m
        assert C.classify(moved) == pose


def test_palm_facing():
    assert C.palm_facing(hand(), "right")
    assert not C.palm_facing(hand(mirror=True), "right")
    assert C.palm_facing(hand(mirror=True), "left")
    assert C.true_hand("Left") == "right"


def test_pinch_and_observe():
    lm = [(100 + x * 50, 300 + y * 50) for x, y in hand()]
    o = C.observe(lm, "right", 1280, 720)
    assert o.pose == C.OPEN and o.palm
    assert abs(o.size - 50 / 1280) < 1e-9
    assert C.pinch_ratio(pen()) < 0.3
