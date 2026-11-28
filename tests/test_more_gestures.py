"""Side-pointing navigation (PowerPoint only) and the v2 routes."""
from gesturecontrol import classifier as C
from gesturecontrol import config
from gesturecontrol.classifier import OTHER, POINT, Obs
from gesturecontrol.context import route
from gesturecontrol.state_machine import LASER
from test_classifier import hand
from test_state_machine import Rig


def rotate_right(lm):
    """Turn a fingers-up hand so the fingers point to the image's right."""
    return [(-y, x) for x, y in lm]


def test_point_shapes_and_direction():
    up = hand((1, 0, 0, 0), "tuck")
    assert C.classify(up) == POINT and C.point_dir(up) == "up"
    right = rotate_right(up)
    assert C.classify(right) == POINT and C.point_dir(right) == "right"
    assert C.point_dir([(-x, y) for x, y in right]) == "left"


def test_removed_signs_are_just_other():
    assert C.classify(hand((0, 0, 0, 1), "out")) == OTHER        # was shaka
    assert C.classify(hand((1, 0, 0, 1), "tuck")) == OTHER       # was rock


def point(direction):
    return Obs(pose=POINT, palm=True, x=0.5, y=0.3, size=0.05, pinch=1.0, dir=direction)


def test_side_point_steps_then_repeats_in_powerpoint():
    r = Rig().arm().feed(point("right"), 0.3, "ppt_show")
    assert r.names() == []                                  # short hold: nothing yet
    r.feed(point("right"), 0.2, "ppt_show")
    assert r.names() == ["point_next"]
    r.feed(point("right"), 1.7, "ppt_show")                 # keep pointing: repeats every 0.8 s
    assert r.names().count("point_next") == 3
    r.feed(point("left"), 0.5, "ppt_show")
    assert r.names()[-1] == "point_prev"


def test_side_point_does_nothing_outside_powerpoint():
    for ctx in ("other", "notes"):
        assert Rig().arm().feed(point("right"), 1.5, ctx).names() == []


def test_point_up_is_still_the_laser():
    r = Rig().arm().feed(point("up"), 0.6, "ppt_show")
    assert r.m.mode == LASER and "point_next" not in r.names()


def test_routes_v2():
    cfg = config.DEFAULTS
    assert route(("point_next",), "ppt_show", cfg) == [("keys", ["RIGHT"])]
    assert route(("point_prev",), "ppt_edit", cfg) == [("keys", ["PRIOR"])]
    assert route(("next",), "ppt_edit", cfg) == [("keys", ["NEXT"])]
    for ctx in ("notes", "other"):                          # no tab / back / undo any more
        for i in ("point_next", "point_prev", "next", "prev"):
            assert route((i,), ctx, cfg) == []
    assert route(("minimize",), "other", cfg) == [("window", "minimize")]
    assert route(("minimize",), "notes", cfg) == [("window", "minimize")]
    assert route(("minimize",), "ppt_show", cfg) == []
    assert route(("restore_min",), "ppt_edit", cfg) == [("window", "restore_min")]
    assert route(("end_show",), "ppt_show", cfg) == [("keys", ["ESCAPE"])]
    assert route(("end_show",), "other", cfg) == []
    assert route(("wheel", 2), "ppt_show", cfg) == []          # no scrolling in a show
    assert route(("wheel", 2), "ppt_edit", cfg) == [("mouse", "wheel", 2)]
    assert route(("toggle_fullscreen",), "ppt_show", cfg) == []
    assert route(("toggle_fullscreen",), "ppt_edit", cfg) == [("keys", ["F5"])]
    assert route(("toggle_fullscreen",), "notes", cfg) == [("window", "toggle")]
