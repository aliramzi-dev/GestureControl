"""State machine and context router, driven by synthetic observations at 12 fps."""
import copy

from gesturecontrol import config
from gesturecontrol.classifier import FIST, OPEN, OTHER, PEN, THUMB_UP, Obs
from gesturecontrol.context import kind, route
from gesturecontrol.state_machine import ARMED, CONFIRM, MOUSE, READY, GestureMachine

DT = 1 / 12


def obs(pose, x=0.5, y=0.3, palm=True, pinch=1.0, size=0.05, dir=None):
    return Obs(pose=pose, palm=palm, x=x, y=y, size=size, pinch=pinch, dir=dir)


class Rig:
    def __init__(self, **over):
        self.cfg = copy.deepcopy(config.DEFAULTS)
        self.cfg.update(over)
        self.m = GestureMachine(self.cfg)
        self.t = 0.0
        self.events = []

    def feed(self, o, secs, ctx="other"):
        """Feed an observation (or a function t -> obs) for secs seconds."""
        end = self.t + secs
        while self.t < end - 1e-9:
            self.t += DT
            cur = o(self.t) if callable(o) else o
            self.events += self.m.update(self.t, cur, ctx)
        return self

    def names(self):
        return [e[0] for e in self.events if e[0] != "move"]

    def arm(self):
        self.feed(obs(OPEN), 0.6)
        assert self.m.mode == ARMED
        self.events.clear()
        return self


def test_arm_needs_steady_facing_open_palm_in_zone():
    assert Rig().feed(obs(OPEN), 0.6).m.mode == ARMED
    assert Rig().feed(obs(OPEN), 0.4).m.mode == READY                  # too short
    assert Rig().feed(obs(OPEN, palm=False), 1.0).m.mode == READY      # back of hand
    assert Rig().feed(obs(OPEN, y=0.95), 1.0).m.mode == READY          # below the zone (keyboard)
    moving = lambda t: obs(OPEN, x=0.2 + t * 0.4)                     # 8 hand sizes / s
    assert Rig().feed(moving, 1.0).m.mode == READY


def test_nothing_fires_unarmed():
    r = Rig().feed(obs(FIST), 0.3).feed(obs(OPEN, palm=False), 0.2).feed(obs(FIST), 1.5, "ppt_show")
    r.feed(obs(PEN), 1.0)
    assert r.names() == ["need_arm"] and r.m.mode == READY            # only a hint


def test_armed_timeout():
    r = Rig().arm().feed(None, 2.9)
    assert r.m.mode == ARMED
    r.feed(None, 0.3)
    assert r.m.mode == READY and r.names() == ["disarmed"]


def test_gesture_extends_armed_window():
    r = Rig().arm().feed(None, 2.0).feed(obs(FIST), 0.3).feed(obs(OPEN), 0.1)
    assert "toggle_fullscreen" in r.names()
    r.feed(None, 2.5)
    assert r.m.mode == ARMED          # 4.9 s after arming, still inside the renewed 3 s


def test_fist_flick_toggles():
    r = Rig().arm().feed(obs(FIST), 0.3).feed(obs(OPEN), 0.2)
    assert r.names() == ["toggle_fullscreen"]
    r.feed(obs(FIST), 0.3).feed(obs(OPEN), 0.2)                      # repeat = toggle back
    assert r.names() == ["toggle_fullscreen", "toggle_fullscreen"]


def test_flick_tolerates_one_dropped_frame():
    r = Rig().arm().feed(obs(FIST), 0.25).feed(obs(OTHER), DT).feed(obs(OPEN), 0.1)
    assert r.names() == ["toggle_fullscreen"]


def moving(pose, dy_per_s, y0=0.3, **kw):
    start = []

    def f(t):
        start.append(t)
        return obs(pose, y=y0 + dy_per_s * (t - start[0]), **kw)
    return f


def test_grab_pull_down_minimizes_lift_up_restores():
    r = Rig().arm().feed(moving(FIST, +0.35), 0.5)            # ~3.5 hand sizes / s down
    assert r.names() == ["minimize"]
    r.feed(obs(OPEN), 0.3)
    assert r.names() == ["minimize"]                          # opening after a grab is no flick
    r = Rig().arm().feed(moving(FIST, -0.35), 0.5)
    assert r.names() == ["restore_min"]


def test_grab_leaving_the_frame_counts_as_pull_down():
    r = Rig().arm().feed(moving(FIST, +0.35), 0.25).feed(None, 0.4)    # ~0.65 of the distance seen
    assert r.names() == ["minimize"]


def test_still_fist_is_no_grab_and_quick_drop_is_nothing():
    assert Rig().arm().feed(obs(FIST), 1.0).names() == []
    assert Rig().arm().feed(obs(FIST), 0.3).feed(None, 0.5).names() == []   # v1 "restore" is gone


def test_grab_in_slide_show_ends_it_and_lift_does_nothing():
    assert Rig().arm().feed(moving(FIST, +0.35), 0.5, "ppt_show").names() == ["end_show"]
    assert Rig().arm().feed(moving(FIST, -0.35), 0.5, "ppt_show").names() == []
    r = Rig()
    r.cfg["gestures"]["end_show"] = False
    assert r.arm().feed(moving(FIST, +0.35), 0.5, "ppt_show").names() == []


def test_flick_is_ignored_in_slide_show():
    r = Rig().arm().feed(obs(FIST), 0.3, "ppt_show").feed(obs(OPEN), 0.2, "ppt_show")
    assert r.names() == []


def test_black_screen_needs_a_still_fist():
    shaky = lambda t: obs(FIST, x=0.5 + 0.03 * (int(t * 12) % 2))   # jumps 0.6 hand sizes each frame
    assert Rig().arm().feed(shaky, 1.5, "ppt_show").names() == []


def test_no_scroll_in_slide_show():
    from gesturecontrol.classifier import VICTORY
    assert Rig().arm().feed(obs(VICTORY), 1.0, "ppt_show").names() == []
    assert Rig().arm().feed(obs(VICTORY), 1.0, "ppt_edit").names() == ["scroll_on"]


def test_fist_hold_black_screen_not_flick():
    r = Rig().arm().feed(obs(FIST), 1.1, "ppt_show")
    assert r.names() == ["black"]
    r.feed(obs(OPEN), 0.2, "ppt_show")                                # opening after a hold
    assert r.names() == ["black"]                                      # ... is not a flick


def test_fist_hold_black_once_per_fist():
    r = Rig().arm().feed(obs(FIST), 3.0, "ppt_show")
    assert r.names() == ["black"]


def test_fist_hold_does_nothing_elsewhere():
    r = Rig().arm().feed(obs(FIST), 2.5, "other").feed(obs(OPEN), 0.2)
    assert r.names() == []
    r = Rig().arm().feed(obs(FIST), 1.5, "notes")                     # notes needs 2 s
    assert r.names() == []


def test_fist_hold_survives_detection_flicker():
    r = Rig().arm().feed(obs(FIST), 0.5, "ppt_show").feed(None, DT, "ppt_show").feed(obs(FIST), 0.6, "ppt_show")
    assert r.names() == ["black"]


def test_clear_notes_needs_thumb_confirmation():
    r = Rig().arm().feed(obs(FIST), 2.1, "notes")
    assert r.names() == ["clear_ask"] and r.m.mode == CONFIRM
    r.feed(obs(THUMB_UP), 0.4, "notes")
    assert r.names() == ["clear_ask", "clear_ok"] and r.m.mode == ARMED


def test_clear_notes_times_out():
    r = Rig().arm().feed(obs(FIST), 2.1, "notes").feed(obs(FIST), 3.1, "notes")
    assert r.names() == ["clear_ask", "clear_cancel"] and r.m.mode == READY


def swipe(direction):
    start = []

    def f(t):                                                          # 12 hand sizes / s
        start.append(t)
        return obs(THUMB_UP, x=0.5 + direction * (t - start[0]) * 0.6)
    return f


PPT = "ppt_show"


def test_swipe_next_prev_and_mirror():
    assert Rig().arm().feed(swipe(+1), 0.4, PPT).names() == ["next"]
    assert Rig().arm().feed(swipe(-1), 0.4, PPT).names() == ["prev"]
    assert Rig(swipe_mirror=True).arm().feed(swipe(+1), 0.4, PPT).names() == ["prev"]
    assert Rig().arm().feed(swipe(+1), 0.4, "ppt_edit").names() == ["next"]


def test_swipe_only_in_powerpoint():
    for ctx in ("other", "notes"):
        assert Rig().arm().feed(swipe(+1), 0.4, ctx).names() == []


def test_swipe_needs_speed_and_cooldown():
    slow = lambda t: obs(THUMB_UP, x=0.5 + t * 0.05)                 # 1 hand size / s
    assert Rig().arm().feed(slow, 1.0, PPT).names() == []
    r = Rig().arm().feed(swipe(+1), 0.5, PPT)
    assert r.names() == ["next"]                                       # cooldown blocks repeats
    r.feed(obs(THUMB_UP), 0.6, PPT).feed(swipe(+1), 0.4, PPT)
    assert r.names() == ["next", "next"]


def test_vertical_thumb_motion_is_not_swipe():
    up = lambda t: obs(THUMB_UP, y=0.5 - t * 0.5, x=0.5 + t * 0.05)
    assert Rig().arm().feed(up, 0.5, PPT).names() == []


def test_swipe_read_from_wrist_path_when_thumb_blurs():
    """One thumb frame, then the fast hand is seen as fist / other (blur)."""
    start = []

    def blur(t):
        start.append(t)
        return obs([FIST, OTHER][len(start) % 2], x=0.5 + (t - start[0]) * 0.6)
    r = Rig().arm().feed(obs(THUMB_UP), DT, PPT).feed(blur, 0.4, PPT)
    assert r.names() == ["next"]


def test_real_fist_after_swipe_still_counts():
    r = Rig().arm().feed(swipe(+1), 0.4, PPT)
    r.feed(obs(FIST, x=0.74), 1.8, PPT)                               # hand stops as a fist
    assert r.names() == ["next", "black"]


def test_disabled_gesture():
    r = Rig()
    r.cfg["gestures"]["fullscreen"] = False
    r.arm().feed(obs(FIST), 0.3).feed(obs(OPEN), 0.2)
    assert r.names() == []


def test_mouse_mode_click_latch_drag_and_exit():
    r = Rig().arm().feed(obs(PEN, pinch=0.2), 0.6)
    assert r.m.mode == MOUSE and r.names()[0] == "mouse_on"
    r.feed(obs(PEN, pinch=0.2), 0.3)
    assert "down" not in r.names()                                     # entry grip is no click
    r.feed(obs(OTHER, pinch=0.5), 0.2).feed(obs(OTHER, pinch=0.2), 0.3)
    assert r.names().count("down") == 1
    r.feed(obs(OTHER, pinch=0.3), 0.2)                                 # hysteresis: still down
    assert "up" not in r.names()
    r.feed(obs(OTHER, pinch=0.5), 0.1)
    assert r.names().count("up") == 1
    assert any(e[0] == "move" for e in r.events)
    r.feed(obs(FIST), 1.5, "ppt_show")                                 # other gestures disabled
    assert "black" not in r.names()
    r.feed(obs(OPEN), 0.6)
    assert r.m.mode == READY and r.names()[-1] == "mouse_off"


def test_mouse_exit_when_hand_lost_releases_button():
    r = Rig().arm().feed(obs(PEN), 0.6).feed(obs(OTHER, pinch=0.5), 0.2).feed(obs(OTHER, pinch=0.1), 0.2)
    r.feed(None, 2.2)
    assert r.names()[-2:] == ["up", "mouse_off"] and r.m.mode == READY


def test_mouse_works_outside_zone_and_maps_region():
    r = Rig().arm().feed(obs(PEN), 0.6)
    r.feed(obs(OTHER, x=0.8, y=0.55, pinch=0.6), 1.0)                 # region corner, below zone
    u, v = [e for e in r.events if e[0] == "move"][-1][1:]
    assert u > 0.95 and v > 0.95 and r.m.mode == MOUSE


def test_pointer_freezes_briefly_on_click():
    r = Rig().arm().feed(obs(PEN), 0.6).feed(obs(OTHER, pinch=0.5), 0.2)
    r.events.clear()
    r.feed(obs(OTHER, pinch=0.1), DT)
    assert [e[0] for e in r.events] == ["down"]                        # no move in the same frame


def test_one_euro_smooths_jitter():
    from gesturecontrol.state_machine import OneEuro
    f = OneEuro(1.0, 4.0)
    out = [f(0.5 + (0.01 if i % 2 else -0.01), i * DT) for i in range(60)]
    assert max(out[30:]) - min(out[30:]) < 0.01                        # jitter of 0.02 damped


def test_router():
    cfg = config.DEFAULTS
    assert route(("toggle_fullscreen",), "ppt_edit", cfg) == [("keys", ["F5"])]
    assert route(("toggle_fullscreen",), "ppt_show", cfg) == []
    assert route(("toggle_fullscreen",), "other", cfg) == [("window", "toggle")]
    assert route(("next",), "ppt_show", cfg) == [("keys", ["RIGHT"])]
    assert route(("prev",), "ppt_edit", cfg) == [("keys", ["PRIOR"])]
    assert route(("next",), "notes", cfg) == []
    assert route(("black",), "ppt_show", cfg) == [("keys", ["B"])]
    assert route(("black",), "notes", cfg) == []
    assert route(("clear_ok",), "notes", cfg) == [("keys", ["CONTROL", "A"]), ("keys", ["DELETE"])]
    assert route(("clear_ok",), "other", cfg) == []


def test_context_kind():
    assert kind("powerpnt.exe", "screenClass", "PowerPoint Slide Show") == "ppt_show"
    assert kind("powerpnt.exe", "PPTFrameClass", "deck.pptx") == "ppt_edit"
    assert kind("samsungnotes.exe", "ApplicationFrameWindow", "Samsung Notes") == "notes"
    assert kind("applicationframehost.exe", "ApplicationFrameWindow", "Samsung Notes") == "notes"
    assert kind("chrome.exe", "Chrome_WidgetWin_1", "x") == "other"
