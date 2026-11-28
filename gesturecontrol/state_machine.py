"""Gesture state machine: arming, hold timers, cooldowns and mouse mode.

Pure and time-injected: update(t, obs, ctx) -> list of intent tuples.
ctx is the foreground app kind: "ppt_show" | "ppt_edit" | "notes" | "other".
"""
import math
from collections import deque

from .classifier import FIST, OPEN, OTHER, PEN, POINT, THUMB_UP, VICTORY

READY, ARMED, CONFIRM, MOUSE, LASER, SCROLL = "ready", "armed", "confirm", "mouse", "laser", "scroll"
PPT = ("ppt_show", "ppt_edit")


class OneEuro:
    """One Euro filter (Casiez 2012): smooth when slow, responsive when fast."""

    def __init__(self, min_cutoff=1.0, beta=4.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class Hold:
    """How long a pose has been held, tolerating short detection dropouts."""
    GRACE = 0.25

    def __init__(self):
        self.reset()

    def reset(self):
        self.since, self.last = None, -1e9

    def see(self, t):
        if t - self.last > self.GRACE:
            self.since = t
        self.last = t

    def dur(self, t):
        if self.since is None or t - self.last > self.GRACE:
            return 0.0
        return t - self.since


class GestureMachine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.holds = {p: Hold() for p in (OPEN, FIST, THUMB_UP, PEN, POINT, VICTORY, self.mouse_pose)}
        self.hist = deque()  # (t, x, y, size, pose)
        self.last_seen = self.last_open = -1e9
        self.to_ready(0.0)

    @property
    def mouse_pose(self):
        """The shape that starts mouse mode: the pen grip, or the user's own (config "mouse_pose")."""
        return self.cfg.get("mouse_pose", PEN)

    @property
    def th(self):
        return self.cfg["thresholds"]

    def on(self, gesture):
        return self.cfg["gestures"].get(gesture, True)

    def to_ready(self, t):
        self.mode, self.progress, self.message = READY, 0.0, ""
        self.deadline = 0.0
        self.swipe_until = 0.0
        self.fist_fired = False      # a hold action already ran for this fist
        self.fist_long = False       # this fist lasted longer than a flick
        self.still_since = None      # when the current fist stopped moving
        self.grab = None             # (t, y, size) of an open -> fist that may become a grab
        self.grab_dy = 0.0
        self.mouse_down = False
        self.hinted = False
        self.point_dir = None            # direction of the current point hold
        self.point_next = 0.0            # when the held side-point fires (again)
        self.swipe_seen = -1e9           # last thumb-up (or fast-moving frame) of a swipe session
        self.swipe_start = 0.0           # when the current session opened
        self.victory_y = 0.0             # hand height when the current V began
        self.last_swipe = (None, -1e9)  # (moved right?, time) of the last swipe
        for h in self.holds.values():
            h.reset()

    def in_zone(self, obs):
        x0, y0, x1, y1 = getattr(self, "zone", None) or self.cfg["zone"]
        return x0 <= obs.x <= x1 and y0 <= obs.y <= y1

    def velocity(self, t, pose=None, window=0.3):
        """Hand velocity in hand-sizes per second over the recent window."""
        pts = [h for h in self.hist if t - h[0] <= window and (pose is None or h[4] in pose)]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.06:
            return 0.0, 0.0
        a, b = pts[0], pts[-1]
        dt = b[0] - a[0]
        size = max(sum(p[3] for p in pts) / len(pts), 1e-6)
        # x is normalized by width, y by height: rescale y to width units (16:9)
        return (b[1] - a[1]) / dt / size, (b[2] - a[2]) * 9 / 16 / dt / size

    def extend(self, t):
        self.deadline = t + self.th["armed_timeout_s"]

    def update(self, t, obs, ctx="other"):
        out = []
        self.holds.setdefault(self.mouse_pose, Hold())      # the mouse shape may change in the settings
        if obs is not None and self.mode not in (MOUSE, LASER) and not self.in_zone(obs):
            obs = None
        pose = obs.pose if obs else None
        if obs:
            self.hist.append((t, obs.x, obs.y, obs.size, pose))
            self.last_seen = t
        while self.hist and t - self.hist[0][0] > 0.6:
            self.hist.popleft()
        if pose in self.holds:
            self.holds[pose].see(t)

        if self.mode == READY:
            self._ready(t, obs, out)
        elif self.mode == ARMED:
            self._armed(t, obs, ctx, out)
        elif self.mode == CONFIRM:
            self._confirm(t, obs, out)
        elif self.mode == MOUSE:
            self._mouse(t, obs, out)
        elif self.mode == LASER:
            self._laser(t, obs, out)
        elif self.mode == SCROLL:
            self._scroll(t, obs, out)
        return out

    def _ready(self, t, obs, out):
        th = self.th
        open_h = self.holds[OPEN]
        steady = obs is not None and math.hypot(*self.velocity(t)) < th["steady_speed"]
        if not (obs and obs.pose == OPEN and obs.palm and steady):
            open_h.reset()
        # a pen grip while not armed: tell the user why nothing happens
        pen_d = self.holds[self.mouse_pose].dur(t)
        if pen_d >= th["pen_hold_s"] and not self.hinted:
            self.hinted = True
            out.append(("need_arm",))
        elif pen_d == 0.0:
            self.hinted = False
        d = open_h.dur(t)
        self.progress = min(d / th["arm_hold_s"], 1.0)
        if d >= th["arm_hold_s"]:
            self.mode, self.progress = ARMED, 0.0
            self.extend(t)
            self.last_open = t
            out.append(("armed",))

    def _armed(self, t, obs, ctx, out):
        th = self.th
        pose = obs.pose if obs else None
        fist, pen = self.holds[FIST], self.holds[self.mouse_pose]
        self.progress = 0.0

        if pose in self.holds:                    # a gesture hand keeps us armed
            self.deadline = max(self.deadline, t + 0.5)
        if t > self.deadline:
            self.to_ready(t)
            out.append(("disarmed",))
            return
        if fist.dur(t) == 0.0:
            self.still_since = None
        if self._swipe(t, obs, pose, ctx, out) or self._grab(t, obs, pose, ctx, out):
            return

        if pose == OPEN:
            # fist -> open flick: maximize / back (F5 in PowerPoint's editor).
            # Ignored in a slide show, where the fist means the black screen.
            if (fist.since is not None and t - fist.last <= th["flick_max_s"] and ctx != "ppt_show"
                    and not self.fist_long and not self.fist_fired and self.on("fullscreen")):
                out.append(("toggle_fullscreen",))
                self.extend(t)
            self.last_open = t
            self.holds[THUMB_UP].reset()
            fist.reset()
            self.fist_fired = self.fist_long = False
            return

        if pose == FIST:
            # hold actions need a STILL fist: a moving one is a grab or a swipe blur
            if math.hypot(*self.velocity(t, window=0.2)) > th["steady_speed"]:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = t
            d = t - self.still_since if self.still_since is not None else 0.0
            # flick_max limits the fist -> open *transition*; the user holds the
            # fist ~1 s before opening (recording), so only a very long fist or
            # one that already fired a hold action stops counting as a flick
            if fist.dur(t) >= th["clear_hold_s"]:
                self.fist_long = True
            target = intent = None
            if ctx == "ppt_show" and self.on("black_screen"):
                target, intent = th["black_hold_s"], ("black",)
            elif ctx == "notes" and self.on("clear_notes"):
                target, intent = th["clear_hold_s"], ("clear_ask",)
            if target and not self.fist_fired:
                if d > 0.25:                       # don't flash the ring during a flick
                    self.progress = min(d / target, 1.0)
                if d >= target:
                    self.fist_fired = True
                    self.extend(t)
                    out.append(intent)
                    if intent[0] == "clear_ask":
                        self.mode, self.confirm_since, self.message = CONFIRM, t, "confirm"
                        self.holds[THUMB_UP].reset()
            return

        if fist.since is not None and fist.dur(t) == 0.0:   # the fist ended without opening
            fist.reset()
            self.fist_fired = self.fist_long = False

        if pose == self.mouse_pose and self.on("mouse"):
            d = pen.dur(t)
            self.progress = min(d / th["pen_hold_s"], 1.0)
            if d >= th["pen_hold_s"]:
                self._enter_mouse(t, obs, out)

        if pose == POINT and obs.dir != self.point_dir:   # a new direction starts a new hold
            self.point_dir = obs.dir
            self.holds[POINT].reset()
            self.holds[POINT].see(t)
        if pose == POINT and obs.dir in ("left", "right") and ctx in PPT and self.on("point_nav"):
            # 👉 / 👈 in PowerPoint: one slide after a short hold, then auto-repeat
            d = self.holds[POINT].dur(t)
            first = th["point_hold_s"]
            self.progress = min(d / first, 1.0)
            if d < 0.05:
                self.point_next = t + first
            if d >= first and t >= self.point_next:
                out.append(("point_next",) if obs.dir == "right" else ("point_prev",))
                self.point_next = t + th["point_repeat_s"]
                self.extend(t)

        if pose == POINT and obs.dir == "up" and ctx == "ppt_show" and self.on("laser"):
            d = self.holds[POINT].dur(t)
            self.progress = min(d / th["laser_hold_s"], 1.0)
            if d >= th["laser_hold_s"]:
                self._enter_pointer(t, obs)
                self.mode, self.seen = LASER, t
                out.append(("laser_on",))

        if pose == VICTORY and ctx != "ppt_show" and self.on("scroll"):   # no scrolling in a show
            d = self.holds[VICTORY].dur(t)
            if d < 0.05:
                self.victory_y = obs.y      # people move while forming the V: count from here
            self.progress = min(d / th["scroll_hold_s"], 1.0)
            if d >= th["scroll_hold_s"]:
                self.mode, self.progress = SCROLL, 0.0
                self.scroll_y0, self.scroll_acc, self.seen, self.scroll_t = self.victory_y, 0.0, t, t
                self.scroll_dir = 0
                out.append(("scroll_on",))

    def _swipe(self, t, obs, pose, ctx, out):
        """Thumb swipe (PowerPoint only). A thumb-up opens a session; the swipe
        itself is read from the wrist path, not the thumb: a fast-moving thumb
        blurs and MediaPipe often reports a fist (user recording: 56 of 83
        frames). The session lives while the thumb is seen or the hand moves
        fast, so a REAL fist (hand stopped) ends it after swipe_session_s and
        then counts normally. Returns True while the session owns the hand."""
        th = self.th
        if ctx not in PPT or not self.on("swipe"):
            return False
        open_ = t - self.swipe_seen < th["swipe_session_s"]
        moving = obs is not None and math.hypot(*self.velocity(t, window=0.2)) > th["steady_speed"]
        # the raw (unfiltered) thumb opens the session: the user's swipe is often
        # done within the first frames the thumb is visible (recording: -17 hand
        # sizes/s while the N-frame filter was still waiting)
        thumb = pose == THUMB_UP or obs is not None and obs.raw == THUMB_UP
        if thumb or moving and open_:
            if not open_:
                self.swipe_start = t              # only motion after the thumb showed up counts
            self.swipe_seen = t
        if t - self.swipe_seen >= th["swipe_session_s"]:
            return False
        self.fist_long = True                     # nothing inside a swipe session is a flick
        if obs is not None and t >= self.swipe_until:
            vx, vy = self.velocity(t, window=min(0.25, t - self.swipe_start + 1e-6))
            right = vx > 0
            # bringing the hand back after a swipe is fast too: block the
            # opposite direction for a while (the user's return strokes: ~1.4 s)
            back = right != self.last_swipe[0] and t - self.last_swipe[1] < th["swipe_back_block_s"]
            if abs(vx) > th["swipe_speed"] and abs(vx) > 1.2 * abs(vy) and not back:
                self.last_swipe = (right, t)
                if self.cfg["swipe_mirror"]:
                    right = not right
                out.append(("next",) if right else ("prev",))
                self.swipe_until = t + th["swipe_cooldown_s"]
                self.extend(t)
                self.hist.clear()
        return True

    def _grab(self, t, obs, pose, ctx, out):
        """Grab: open palm -> fist quickly, then pull the fist down (minimize the
        window; in a slide show: end it) or lift it up (bring back the window
        we minimized last). Pulling down often leaves the frame or the zone:
        losing the hand after half the distance counts too. True when it fired."""
        th = self.th
        if (self.grab is None and pose == FIST and self.holds[FIST].dur(t) < 0.15 and not self.fist_fired
                and t - self.last_open <= th["grab_open_s"]):
            self.grab = (t, obs.y, obs.size)
            self.grab_dy = 0.0
        if self.grab is None:
            return False
        t0, y0, size = self.grab
        if t - t0 > th["grab_window_s"] or pose == OPEN:
            self.grab = None
            return False
        intent = None
        if obs is not None:
            self.grab_dy = dy = (obs.y - y0) * 9 / 16 / max(size, 1e-6)   # hand sizes, down = +
            if dy >= th["grab_dist"]:
                intent = "minimize"
            elif dy <= -th["grab_dist"]:
                intent = "restore_min"
        elif self.grab_dy >= 0.5 * th["grab_dist"]:
            intent = "minimize"
        if ctx == "ppt_show":
            intent = "end_show" if intent == "minimize" else None
        if intent is None or not self.on(intent):
            return False
        out.append((intent,))
        self.grab = None
        self.fist_fired = self.fist_long = True
        self.extend(t)
        return True

    def _back_to_armed(self, t, out, intent):
        out.append((intent,))
        self.mode, self.progress = ARMED, 0.0
        for h in self.holds.values():
            h.reset()
        self.extend(t)

    def _laser(self, t, obs, out):
        """PowerPoint laser pointer: the palm steers it like the mouse; it
        switches off once the hand stops pointing for a moment."""
        if obs is None or obs.pose != POINT:
            if t - self.seen > self.th["laser_exit_s"]:
                self._back_to_armed(t, out, "laser_off")
            return
        self.seen = t
        u, v = self.map_pointer(obs.x, obs.y)
        out.append(("move", self.fx(u, t), self.fy(v, t)))

    def _scroll(self, t, obs, out):
        """Joystick scrolling: the further the hand is above/below where the
        victory sign started, the faster it scrolls (dead zone in the middle)."""
        th = self.th
        if obs is None or obs.pose != VICTORY:
            if t - self.seen > th["scroll_exit_s"]:
                self._back_to_armed(t, out, "scroll_off")
            return
        self.seen = t
        dt, self.scroll_t = t - self.scroll_t, t
        dy = (self.scroll_y0 - obs.y) * 9 / 16 / max(obs.size, 1e-6)   # hand sizes, up = +
        excess = abs(dy) - th["scroll_deadzone"]
        self.progress = min(max(excess, 0.0) / 1.5, 1.0)
        if excess <= 0:
            self.scroll_acc = 0.0
            return
        sign = 1 if dy > 0 else -1
        # one direction per V: the hand dropping back after scrolling up only stops
        # it (user's reps: up stroke, then the hand rests lower than it started).
        # Scrolling the other way = open the hand and make the V again.
        if self.scroll_dir and sign != self.scroll_dir:
            self.scroll_acc = 0.0
            return
        self.scroll_dir = sign
        if self.cfg.get("scroll_invert"):                    # learned: "drag the page" users
            sign = -sign
        self.scroll_acc += sign * excess * th["scroll_speed"] * dt
        notches = int(self.scroll_acc)
        if notches:
            self.scroll_acc -= notches
            out.append(("wheel", notches))

    def _enter_pointer(self, t, obs):
        """Shared by mouse and laser: the mapped region is centred where the
        hand is now, so the pointer starts mid-screen from any seat."""
        self.progress = 0.0
        self.mouse_center = (obs.x, obs.y)
        m = self.cfg["mouse"]
        self.fx = OneEuro(m["min_cutoff"], m["beta"])
        self.fy = OneEuro(m["min_cutoff"], m["beta"])
        for h in self.holds.values():
            h.reset()

    def _enter_mouse(self, t, obs, out):
        self._enter_pointer(t, obs)
        self.mode = MOUSE
        # the pen grip itself pinches thumb and index: no click until the
        # fingers have opened once (README, "pen vs click")
        self.click_armed = False
        self.mouse_down = False
        self.freeze_until = 0.0
        self.last_seen = t
        self.shape = obs.pose            # last recognized shape (fist mode: blurred frames do not count)
        self.shape_t = {obs.pose: t}     # when each shape was last seen
        self.grabbing = False
        self.closed = False
        out.append(("mouse_on",))

    def _confirm(self, t, obs, out):
        th = self.th
        thumb = self.holds[THUMB_UP]
        left = th["confirm_timeout_s"] - (t - self.confirm_since)
        if obs and obs.pose == THUMB_UP and thumb.dur(t) >= th["confirm_hold_s"]:
            out.append(("clear_ok",))
            self.mode, self.message, self.progress = ARMED, "", 0.0
            self.extend(t)
            return
        self.progress = max(left / th["confirm_timeout_s"], 0.0)
        if left <= 0:
            out.append(("clear_cancel",))
            self.to_ready(t)

    def map_pointer(self, x, y):
        """Hand position -> screen 0..1. The region (fraction of the frame,
        shrunk by sensitivity) is centred on where mouse mode was entered.
        With a screen.Mapper attached (v3) the absolute / per-monitor mapping is used,
        so the real pointer lands where the live pointer was drawn."""
        mapper = getattr(self, "mapper", None)
        if mapper is not None:
            return mapper.frac(x, y, self.mouse_center)
        rw, rh = self.cfg["mouse"]["size"]
        s = max(self.cfg["mouse"]["sensitivity"], 0.1)
        cx, cy = self.mouse_center
        u = (x - cx) * s / rw + 0.5
        v = (y - cy) * s / rh + 0.5
        return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)

    def _mouse_fist(self, t, obs, out):
        """The user's own mouse (v3): the mouse shape moves the pointer.
        mouse shape -> fist: click. The pointer goes back to where it was just before the hand
        started closing (closing the hand shifts the palm) and stays still while the fist is
        held, unless the fist travels over half a hand size: then it is a drag. The button is
        released as soon as the fist ends, whatever shape follows.
        fist -> open hand: release, then maximize the window under the pointer.
        open hand -> fist: grab the window under the pointer (restored if maximized); it follows
        the fist; fist -> open: drop it. Dislike (close_pose): close the window under the pointer.
        Open hand held still for at least 1.2 s: leave mouse mode."""
        th = self.th
        pose = obs.pose
        known = pose not in (None, OTHER, "none")
        u, v = self.map_pointer(obs.x, obs.y)
        u, v = self.fx(u, t), self.fy(v, t)
        trail = self.shape_t.setdefault("_trail", [])
        trail.append((t, u, v))
        del trail[:-30]
        if pose == FIST and self.shape != FIST and not self.mouse_down and not self.grabbing:
            if self.shape == OPEN or t - self.shape_t.get(OPEN, -1e9) < 0.4:
                self.grabbing = True
                out.append(("grab_window",))
            else:
                back = next(((pu, pv) for pt, pu, pv in reversed(trail) if pt <= t - 0.3), trail[0][1:])
                out.append(("move",) + back)                     # where it pointed before the hand closed
                self.mouse_down, self.drag = True, False
                self.fist_at = (obs.x, obs.y, obs.size)
                out.append(("down",))
        if pose == FIST:
            self.shape_t["_fist"] = t
        elif self.mouse_down or self.grabbing:
            gone = t - self.shape_t.get("_fist", t)
            if known or gone >= (0.35 if self.drag else 0.25):  # the fist has ended
                if self.grabbing:
                    if pose == OPEN or not known:
                        self.grabbing = False
                        out.append(("drop_window",))
                else:
                    self.mouse_down = False
                    out.append(("up",))
                    if pose == OPEN:
                        out.append(("maximize_here",))
        if known:
            self.shape = pose
            self.shape_t[pose] = t
        if self.mouse_down and not self.drag:
            fx, fy, fs = self.fist_at
            if (obs.x - fx) ** 2 + ((obs.y - fy) * 9 / 16) ** 2 > (0.6 * fs) ** 2:
                self.drag = True                                 # the fist moved: drag from here on
        close = self.cfg.get("close_pose")
        closing = close is not None and (pose == close or (close == "dislike" and obs.thumb_down))
        if closing:
            since = self.shape_t.setdefault("_close_since", t)
            if not self.closed and t - since >= 0.4:
                self.closed = True
                out.append(("close_here",))
        elif known:
            self.shape_t.pop("_close_since", None)
            self.closed = False
        open_h = self.holds[OPEN]
        if pose != OPEN:
            open_h.reset()
        exit_s = max(th["mouse_exit_open_s"], 1.2)
        self.progress = min(open_h.dur(t) / exit_s, 1.0)
        if open_h.dur(t) >= exit_s and not self.grabbing:
            self._exit_mouse(t, out)
            return
        if not (self.mouse_down and not self.drag):              # still while a click is held
            out.append(("move", u, v))

    def _exit_mouse(self, t, out):
        if getattr(self, "grabbing", False):
            self.grabbing = False
            out.append(("drop_window",))
        if self.mouse_down:
            out.append(("up",))
        out.append(("mouse_off",))
        self.to_ready(t)

    def _mouse(self, t, obs, out):
        th = self.th
        if obs is None:
            if t - self.last_seen > th["mouse_lost_s"]:
                self._exit_mouse(t, out)
            return
        if self.cfg.get("mouse_click") == "fist":
            self._mouse_fist(t, obs, out)
            return
        open_h = self.holds[OPEN]
        if obs.pose != OPEN:
            open_h.reset()
        self.progress = min(open_h.dur(t) / th["mouse_exit_open_s"], 1.0)
        if open_h.dur(t) >= th["mouse_exit_open_s"]:
            self._exit_mouse(t, out)
            return

        if not self.click_armed:
            self.click_armed = obs.pinch > th["pinch_release"]
        elif not self.mouse_down and obs.pinch < th["pinch_press"]:
            self.mouse_down = True
            self.freeze_until = t + th["click_freeze_s"]
            out.append(("down",))
        elif self.mouse_down and obs.pinch > th["pinch_release"]:
            self.mouse_down = False
            out.append(("up",))

        u, v = self.map_pointer(obs.x, obs.y)
        u, v = self.fx(u, t), self.fy(v, t)
        if t >= self.freeze_until:
            out.append(("move", u, v))
