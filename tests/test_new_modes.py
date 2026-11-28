"""Laser pointer, scroll and the per-app swipe routes."""
from gesturecontrol import config
from gesturecontrol.classifier import OPEN, OTHER, POINT, VICTORY
from gesturecontrol.context import route
from gesturecontrol.state_machine import ARMED, LASER, SCROLL
from test_state_machine import DT, Rig, obs


def test_laser_only_in_slideshow():
    r = Rig().arm().feed(obs(POINT, dir="up"), 0.6, "ppt_show")
    assert r.m.mode == LASER and r.names() == ["laser_on"]
    assert any(e[0] == "move" for e in r.feed(obs(POINT, x=0.6, dir="up"), 0.3, "ppt_show").events)
    r.feed(obs(OTHER), 0.8, "ppt_show")
    assert r.m.mode == ARMED and r.names()[-1] == "laser_off"
    assert Rig().arm().feed(obs(POINT, dir="up"), 1.0, "other").m.mode == ARMED   # nothing outside a show


def test_laser_survives_a_flicker():
    r = Rig().arm().feed(obs(POINT, dir="up"), 0.6, "ppt_show").feed(obs(OTHER), 2 * DT, "ppt_show")
    r.feed(obs(POINT, dir="up"), 0.3, "ppt_show")
    assert r.m.mode == LASER


def test_scroll_up_down_deadzone_and_exit():
    r = Rig().arm().feed(obs(VICTORY), 0.5)
    assert r.m.mode == SCROLL and r.names() == ["scroll_on"]
    r.events.clear()
    r.feed(obs(VICTORY, y=0.31), 1.0)                       # inside the dead zone
    assert not any(e[0] == "wheel" for e in r.events)
    r.feed(obs(VICTORY, y=0.21), 1.0)                       # ~1 hand size higher: scroll up
    up = sum(e[1] for e in r.events if e[0] == "wheel")
    assert up >= 3
    r.events.clear()
    r.feed(obs(VICTORY, y=0.39), 1.5)                       # hand dropped below the start ...
    assert not any(e[0] == "wheel" for e in r.events)       # ... only stops: one direction per V
    r.feed(obs(OPEN), 0.5).feed(obs(VICTORY), 0.5).feed(obs(VICTORY, y=0.39), 1.0)   # new V: down
    assert sum(e[1] for e in r.events if e[0] == "wheel") <= -3
    r.feed(obs(OPEN), 0.5)
    assert r.m.mode == ARMED and "scroll_off" in r.names()


def test_new_routes():
    cfg = config.DEFAULTS
    assert route(("laser_on",), "ppt_show", cfg) == [("keys", ["CONTROL", "L"])]
    assert route(("laser_off",), "ppt_show", cfg) == [("keys", ["CONTROL", "A"])]
    assert route(("laser_on",), "other", cfg) == []
    assert route(("wheel", -2), "other", cfg) == [("mouse", "wheel", -2)]


def test_scroll_invert_learned_for_drag_the_page_users():
    r = Rig(scroll_invert=True).arm().feed(obs(VICTORY), 0.5)
    r.feed(obs(VICTORY, y=0.21), 1.0)                       # hand up = page down
    assert sum(e[1] for e in r.events if e[0] == "wheel") <= -3


def test_scroll_counts_the_motion_made_while_forming_the_v():
    start = []

    def stroke(t):                                          # V appears and moves up at once
        start.append(t)
        return obs(VICTORY, y=0.3 - 0.25 * min(t - start[0], 0.5))
    r = Rig().arm().feed(stroke, 1.2)
    assert sum(e[1] for e in r.events if e[0] == "wheel") >= 2
