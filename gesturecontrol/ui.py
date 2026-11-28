"""Tray icon, always-on-top status pill, popups, gesture guide and calibration."""
import copy
import ctypes
import logging
import os
import tkinter as tk
import tkinter.font as tkfont

import pystray
from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import camsetup, config, personal, wizard
from . import theme as T
from .guide import EMOJI_FONT, POSE_NAMES, Guide

log = logging.getLogger("gc.ui")
user32 = ctypes.WinDLL("user32", use_last_error=True)

LABELS = {"off": "Off", "ready": "Ready", "armed": "Armed  •  make a gesture", "confirm": "Give a thumbs up to confirm",
          "mouse": "Mouse mode", "laser": "Laser pointer", "scroll": "Scroll", "error": "Camera unavailable"}
KEY = "#010203"           # transparent colour: everything painted with it is see-through
GWL_EXSTYLE = -20
# layered + click-through + never takes focus + no taskbar button + topmost
EX = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080 | 0x00000008


def no_focus(win):
    """Make a Tk window click-through and non-activating, so the foreground app
    (the one gestures act on) never loses focus to our overlay."""
    win.update_idletasks()
    hwnd = user32.GetParent(win.winfo_id()) or win.winfo_id()
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, user32.GetWindowLongW(hwnd, GWL_EXSTYLE) | EX)


def rounded(cv, x0, y0, x1, y1, r, **kw):
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
           x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


def tray_image(color):
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((1, 1, 63, 63), fill=color)
    try:
        d.text((32, 34), "✋", font=ImageFont.truetype(EMOJI_FONT, 38), embedded_color=True, anchor="mm")
    except OSError:
        d.ellipse((22, 22, 42, 42), fill="white")
    return img


class App:
    def __init__(self, cfg, engine, toggle, set_autostart, seconds=None):
        self.cfg, self.engine, self.toggle, self.set_autostart = cfg, engine, toggle, set_autostart
        self.file_dry = config.load()["dry_run"]   # a --dry-run flag is not written back
        self.seconds = seconds
        T.load_fonts()
        self.root = tk.Tk()
        self.root.withdraw()
        self._build_overlay()
        self._build_popup()
        self.calib = self.guide = self.wiz = self.setup = None
        self.last_mode = None
        self.popup_after = None
        self.tray = pystray.Icon("GestureControl", tray_image(T.READY), "GestureControl", self._menu())

    # ---- status pill (top right) ---------------------------------------------
    W, H = 340, 58

    def _build_overlay(self):
        w = self.ov = tk.Toplevel(self.root)
        w.overrideredirect(True)
        w.attributes("-topmost", True, "-alpha", 0.94, "-transparentcolor", KEY)
        w.configure(bg=KEY)
        w.geometry(f"{self.W}x{self.H}+{w.winfo_screenwidth() - self.W - 16}+14")
        cv = self.cv = tk.Canvas(w, width=self.W, height=self.H, bg=KEY, highlightthickness=0)
        cv.pack()
        rounded(cv, 1, 1, self.W - 1, self.H - 1, 26, fill=T.INK, outline="")
        cx, cy, r = 31, self.H // 2, 17
        cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#363C4B", width=4)
        self.ring = cv.create_arc(cx - r, cy - r, cx + r, cy + r, start=90, extent=0, style="arc",
                                  outline="white", width=4)
        self.dot = cv.create_oval(cx - 8, cy - 8, cx + 8, cy + 8, fill=T.READY, outline="")
        self.text = cv.create_text(60, 20, text="", fill="white", font=T.font(11, True), anchor="w")
        self.sub = cv.create_text(60, 40, text="", fill="#AEB4C2", font=T.font(9), anchor="w")
        self.rec = cv.create_oval(self.W - 24, cy - 4, self.W - 16, cy + 4, fill="", outline="")
        no_focus(w)

    def _build_popup(self):
        p = self.pop = tk.Toplevel(self.root)
        p.overrideredirect(True)
        p.attributes("-topmost", True, "-alpha", 0.95, "-transparentcolor", KEY)
        p.configure(bg=KEY)
        self.pop_cv = tk.Canvas(p, bg=KEY, highlightthickness=0)
        self.pop_cv.pack()
        self.pop_font = tkfont.Font(root=self.root, font=T.font(15, True))
        p.withdraw()

    def show_popup(self, text, secs):
        tw = self.pop_font.measure(text)
        w, h = tw + 64, 56
        cv = self.pop_cv
        cv.delete("all")
        cv.config(width=w, height=h)
        color = T.STATE.get(self.engine.status["mode"], T.READY)
        rounded(cv, 1, 1, w - 1, h - 1, 26, fill=T.INK, outline="")
        cv.create_oval(20, h // 2 - 5, 30, h // 2 + 5, fill=color, outline="")
        cv.create_text(40, h // 2 + 1, text=T.rtl(text), fill="white", font=self.pop_font, anchor="w")
        self.pop.geometry(f"{w}x{h}+{(self.pop.winfo_screenwidth() - w) // 2}+80")
        self.pop.deiconify()
        no_focus(self.pop)
        if self.popup_after:
            self.root.after_cancel(self.popup_after)
        self.popup_after = self.root.after(int(secs * 1000), self.pop.withdraw)

    def tick(self):
        st = self.engine.status
        mode = "off" if not self.cfg["enabled"] else st["mode"]
        color = T.STATE.get(mode, T.READY)
        self.cv.itemconfig(self.dot, fill=color)
        self.cv.itemconfig(self.ring, extent=-359.9 * st["progress"] if mode != "off" else 0, outline=color)
        label = LABELS.get(mode, mode) + ("  (live test)" if self.engine.live_test else
                                          "  (dry run)" if self.cfg["dry_run"] else "")
        self.cv.itemconfig(self.text, text=T.rtl(label))
        cam_on = st["camera"] == "on"
        if mode == "off":
            sub = f"Turn on: {self.engine.hotkey or 'tray menu'}"
        elif not cam_on:
            sub = "Connecting to the camera…"
        elif self.engine.capture is not None:
            sub = "Training in progress"
        elif st.get("lock_msg"):
            sub = st["lock_msg"]                     # someone else / several look-alikes: nothing runs
        else:
            sub = POSE_NAMES.get(st["pose"], "No hand detected")
            if not st["pose"] and self.engine.cam_id != "webcam":
                sub = "Phone camera  •  " + sub
            if st["pose"] and self.engine.live_test:
                sub += f"  {st.get('conf', 0) * 100:.0f}%"
        self.cv.itemconfig(self.sub, text=T.rtl(sub))
        self.cv.itemconfig(self.rec, fill="#FF5A5F" if cam_on else "")   # camera-on light
        if (mode, self.engine.cam_name) != self.last_mode:
            self.last_mode = (mode, self.engine.cam_name)
            self.tray.icon = tray_image(color)
            self.tray.title = f"GestureControl - {LABELS.get(mode, mode)} - {self.engine.cam_name}"
            self.tray.update_menu()
        if self.engine.need_setup and self.setup is None and self.wiz is None:
            self.engine.need_setup = None
            self.open_camera_setup(train_after=True)      # a new camera: orientation, 9 points, training
        while not self.engine.notices.empty():
            self.show_popup(*self.engine.notices.get())
        if self.calib is not None:
            self._calib_tick()
        if self.guide is not None:
            self.guide.tick()
        self.root.after(50, self.tick)

    # ---- guide ---------------------------------------------------------------
    def open_guide(self):
        if self.guide is not None:
            self.guide.win.deiconify()
            self.guide.win.lift()
            return

        def closed():
            self.guide = None
        self.guide = Guide(self.root, self.cfg, self.engine.status, closed, self.save)

    # ---- training wizard -------------------------------------------------------
    def open_wizard(self, steps):
        if self.wiz is not None and self.wiz.win is not None:
            self.wiz.win.lift()
            return
        from .app import resource
        if self.guide is not None:
            self.guide.close()

        def done(trained):
            self.wiz = None
            if trained:
                self.engine.notify("Personal model saved and activated", 3.0)
            elif self.cfg.get("first_run_wizard", True):   # cancelled: don't ask again at every start
                self.cfg["first_run_wizard"] = False
                self.save()
                self.engine.notify("You can start training any time from the tray menu", 4.0)
        extra = next((p for p in (resource("data/user_recording.jsonl"), resource("tests/data/user_recording.jsonl"))
                      if os.path.exists(p)), None)                 # bundled in the exe / source tree
        if self.engine.cam_id != "webcam":
            extra = None              # webcam recordings have another distribution: not for this camera
        self.wiz = wizard.Wizard(self.root, self.cfg, self.engine, steps, done, import_path=extra)

    # ---- camera setup (orientation + 9-point calibration) -------------------------
    def open_camera_setup(self, train_after=False, orient=True, calib=True):
        if self.setup is not None and self.setup.win is not None:
            self.setup.win.lift()
            return
        if self.wiz is not None or self.calib is not None:
            return
        if self.guide is not None:
            self.guide.close()

        def done(ok):
            self.setup = None
            self.engine.camera["setup_done"] = True       # don't start the chain again for this camera
            self.engine.save_camera()
            if not (personal.PROFILE_DIR / "model.json").exists() and (train_after or ok):
                self.engine.notify("Now train the gestures for this camera", 3.0)
                self.root.after(600, self.open_wizard, wizard.plan())
        self.setup = camsetup.CameraSetup(self.root, self.cfg, self.engine, done, orient=orient, calib=calib)

    def _set_cam(self, key, value):
        def act(icon, item):
            self.engine.camera[key] = value
            self.engine.save_camera()
        return act

    def _flip_cam(self, key):
        def act(icon, item):
            self.engine.camera[key] = not self.engine.camera.get(key, False)
            self.engine.save_camera()
        return act

    def _set_cfg(self, keys, value, rebuild=False):
        def act(icon, item):
            d = self.cfg
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = value
            self.save()
            if rebuild:
                self.engine.build_mapper()
        return act

    def _is_cfg(self, keys, value):
        def get(item):
            d = self.cfg
            for k in keys:
                d = d[k]
            return d == value
        return get

    def _monitor_label(self, k):
        mons = self.engine.mons
        if k >= len(mons):
            return f"Monitor {k + 1} only"
        l, t, r, b = mons[k]["rect"]
        return f"Monitor {k + 1} only  ({r - l}×{b - t}{', primary' if mons[k]['primary'] else ''})"

    def _wizard_action(self, steps):
        return lambda icon, item: self.root.after(0, self.open_wizard, steps)

    def _live_test(self, icon, item):
        self.engine.live_test = not self.engine.live_test
        self.engine.notify("Live test mode: only shows what was detected, no actions are performed"
                           if self.engine.live_test else "Live test turned off", 3.0)

    # ---- tray ----------------------------------------------------------------
    def save(self):
        c = copy.deepcopy(self.cfg)
        c["dry_run"] = self.file_dry
        config.save(c)

    def _flip(self, *keys):
        def act(icon, item):
            d = self.cfg
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = not d[keys[-1]]
            if keys == ("dry_run",):
                self.file_dry = self.cfg["dry_run"]
            if keys == ("autostart",):
                self.set_autostart(self.cfg["autostart"])
            self.save()
        return act

    def _checked(self, *keys):
        def get(item):
            d = self.cfg
            for k in keys:
                d = d[k]
            return bool(d)
        return get

    def _flip_lock(self, icon, item):
        self.cfg["user_lock"] = not self.cfg["user_lock"]
        self.save()
        self.engine.reload_profile()

    def _set_res(self, wh):
        def act(icon, item):
            self.cfg["phone_width"], self.cfg["phone_height"] = wh
            self.save()
            self.engine.reconnect()
        return act

    def _set_facing(self, v):
        def act(icon, item):
            self.cfg["phone_facing"] = v
            self.save()
            self.engine.reconnect()                     # the app opens the other camera on the next connect
        return act

    def _set_hand(self, hand):
        def act(icon, item):
            self.cfg["hand"] = hand
            self.save()
        return act

    def _menu(self):
        M, I = pystray.Menu, pystray.MenuItem
        g = [("fullscreen", "✊→✋  Maximize window / start slideshow"),
             ("minimize", "✋→✊⬇  Minimize window"), ("restore_min", "✋→✊⬆  Restore window"),
             ("end_show", "✋→✊⬇  End slideshow"), ("swipe", "👍↔  Next / previous slide"),
             ("point_nav", "👉👈  Next / previous slide"), ("black_screen", "✊ 1 s  Black screen"),
             ("clear_notes", "✊ 2 s  Clear Notes page"), ("laser", "☝  Laser pointer"),
             ("scroll", "✌↕  Scroll"), ("mouse", "🤏  Mouse mode")]
        one = [I(f"{wizard.NAME[k]}", self._wizard_action(wizard.plan([k], enroll=False, negative=False)))
               for k in wizard.ORDER]
        return M(
            I("Gesture guide", lambda i, it: self.root.after(0, self.open_guide), default=True),
            I(lambda it: f"Enabled ({self.engine.hotkey or 'no hotkey'})", lambda i, it: self.toggle(),
              checked=self._checked("enabled")),
            I("Live test mode (display only, no actions)", self._live_test, checked=lambda it: self.engine.live_test),
            I("Dry-run mode (no keys sent)", self._flip("dry_run"), checked=self._checked("dry_run")),
            M.SEPARATOR,
            I("Retrain everything", self._wizard_action(wizard.plan())),
            I("Retrain moving gestures", self._wizard_action(
                wizard.plan(personal.DYNAMIC, enroll=False, negative=False))),
            I("Retrain one gesture", M(*one)),
            I("Re-enroll user (e.g. changed clothes)", self._wizard_action(wizard.plan([], negative=False, rounds=()))),
            I("Lock to this user", self._flip_lock, checked=self._checked("user_lock")),
            I("Restore last minimized window", lambda i, it: self.engine.dispatcher.restore_minimized()),
            M.SEPARATOR,
            I("Gestures", M(*[I(lbl, self._flip("gestures", k), checked=self._checked("gestures", k)) for k, lbl in g])),
            I("Hand", M(*[I(lbl, self._set_hand(h), radio=True, checked=lambda it, h=h: self.cfg["hand"] == h)
                         for h, lbl in (("right", "Right"), ("left", "Left"), ("any", "Either"))])),
            I("Reverse swipe direction", self._flip("swipe_mirror"), checked=self._checked("swipe_mirror")),
            I("Fullscreen in PowerPoint = start slideshow", self._flip("ppt_f5_on_fullscreen"),
              checked=self._checked("ppt_f5_on_fullscreen")),
            M.SEPARATOR,
            I(lambda it: f"Camera: {self.engine.cam_name}", M(
                I("Orientation and 9-point calibration…", lambda i, it: self.root.after(0, self.open_camera_setup)),
                I("9-point calibration only…",
                  lambda i, it: self.root.after(0, lambda: self.open_camera_setup(orient=False))),
                I("Image rotation", M(*[I(f"{d}°", self._set_cam("rotate", d), radio=True,
                                       checked=lambda it, d=d: self.engine.camera.get("rotate", 0) == d)
                                     for d in (0, 90, 180, 270)])),
                I("Mirror (flip left and right)", self._flip_cam("mirror"),
                  checked=lambda it: bool(self.engine.camera.get("mirror", False))),
                M.SEPARATOR,
                I("Use phone/tablet automatically (USB)", self._flip("phone_camera"),
                  checked=self._checked("phone_camera")),
                I("Phone camera", M(*[I(lbl, self._set_facing(v), radio=True,
                                       checked=self._is_cfg(("phone_facing",), v))
                                     for v, lbl in (("front", "Front"), ("back", "Back"))])),
                I("Phone resolution", M(*[I(lbl, self._set_res(wh), radio=True,
                                     checked=lambda it, wh=wh: (self.cfg["phone_width"], self.cfg["phone_height"]) == wh)
                                   for wh, lbl in (((1280, 720), "720p"), ((1920, 1080), "1080p"))])),
            )),
            I("Hand-to-screen mapping", M(
                I("Absolute (9-point calibration)", self._set_cfg(("mapping", "mode"), "absolute", True), radio=True,
                  checked=self._is_cfg(("mapping", "mode"), "absolute")),
                I("Relative (as in earlier versions)", self._set_cfg(("mapping", "mode"), "relative", True), radio=True,
                  checked=self._is_cfg(("mapping", "mode"), "relative")),
                M.SEPARATOR,
                I("All monitors", self._set_cfg(("mapping", "monitor"), None, True), radio=True,
                  checked=self._is_cfg(("mapping", "monitor"), None)),
                *[I(lambda it, k=k: self._monitor_label(k), self._set_cfg(("mapping", "monitor"), k, True), radio=True,
                    checked=self._is_cfg(("mapping", "monitor"), k),
                    visible=lambda it, k=k: k < len(self.engine.mons)) for k in range(4)],
            )),
            I("Live hand pointer", M(
                I("On", self._flip("overlay", "enabled"), checked=self._checked("overlay", "enabled")),
                I("Dimmed pointer when not armed", self._flip("overlay", "ready_visible"),
                  checked=self._checked("overlay", "ready_visible")),
                M.SEPARATOR,
                *[I(lbl, self._set_cfg(("overlay", "style"), v), radio=True, checked=self._is_cfg(("overlay", "style"), v))
                  for v, lbl in (("dot", "Dot only"), ("skeleton", "Dot + hand skeleton"), ("icon", "Dot + hand-shape icon"))],
                M.SEPARATOR,
                *[I(lbl, self._set_cfg(("overlay", "size"), v), radio=True, checked=self._is_cfg(("overlay", "size"), v))
                  for v, lbl in ((0.75, "Small"), (1.0, "Normal"), (1.4, "Large"))],
                M.SEPARATOR,
                *[I(lbl, self._set_cfg(("overlay", "opacity"), v), radio=True,
                    checked=self._is_cfg(("overlay", "opacity"), v))
                  for v, lbl in ((0.6, "Translucent"), (0.9, "Solid"))],
            )),
            I("Gesture-zone calibration…", lambda i, it: self.root.after(0, self.open_calibration)),
            I("Gesture → app → action table (actions.json)",
              lambda i, it: os.startfile(config.APP_DIR / "actions.json")),
            I("Open settings file", lambda i, it: os.startfile(config.CONFIG_PATH)),
            I("Log folder", lambda i, it: os.startfile(config.LOG_DIR)),
            I("Start with Windows", self._flip("autostart"), checked=self._checked("autostart")),
            M.SEPARATOR,
            I("Exit", lambda i, it: self.root.after(0, self.quit)),
        )

    # ---- calibration -----------------------------------------------------------
    def open_calibration(self):
        if self.calib is not None:
            self.calib.lift()
            return
        w = self.calib = tk.Toplevel(self.root)
        w.title("GestureControl - Calibration")
        w.configure(bg=T.PAPER)
        w.attributes("-topmost", True)
        w.protocol("WM_DELETE_WINDOW", self.close_calibration)
        tk.Label(w, text=T.rtl("Calibration"), font=T.font(18, True), bg=T.PAPER, fg=T.INK).pack(anchor="w", padx=20, pady=(14, 0))
        tk.Label(w, text=T.wrap("Sit where you normally work and hold your palm facing the camera. "
                                "Green box: where gestures are accepted. Blue box: the range of hand movement in mouse mode.",
                                T.font(10), 620),
                 font=T.font(10), bg=T.PAPER, fg=T.MUTED, justify="left").pack(anchor="w", padx=20)
        self.calib_img = tk.Label(w, bg="black")
        self.calib_img.pack(padx=20, pady=10)
        self.calib_info = tk.Label(w, text="", font=T.font(11, True), bg=T.PAPER, fg=T.INK)
        self.calib_info.pack(anchor="w", padx=20)
        zone_var = tk.DoubleVar(value=self.engine.zone[3])
        sens_var = tk.DoubleVar(value=self.cfg["mouse"]["sensitivity"])
        for label, var, lo, hi, res, cmd in (
                ("Lower edge of the gesture zone", zone_var, 0.3, 1.0, 0.05, lambda v: self.engine.zone.__setitem__(3, float(v))),
                ("Mouse pointer speed", sens_var, 0.5, 2.5, 0.1,
                 lambda v: self.cfg["mouse"].__setitem__("sensitivity", float(v)))):
            tk.Scale(w, label=T.rtl(label), from_=lo, to=hi, resolution=res, orient="horizontal", variable=var,
                     command=cmd, font=T.font(10), bg=T.PAPER, highlightthickness=0).pack(fill="x", padx=20)
        row = tk.Frame(w, bg=T.PAPER)
        row.pack(fill="x", padx=20, pady=12)
        tk.Button(row, text=T.rtl("Save"), width=12, font=T.font(11), relief="flat", bg=T.INK, fg="white",
                  command=lambda: (self.save(), self.engine.save_camera(),
                                   self.close_calibration())).pack(side="left", padx=4)
        tk.Button(row, text=T.rtl("Cancel"), width=12, font=T.font(11), relief="flat",
                  command=self.close_calibration).pack(side="left", padx=4)
        self.engine.calibrating = True

    def close_calibration(self):
        self.engine.calibrating = False
        self.engine.preview = None
        if self.calib is not None:
            self.calib.destroy()
            self.calib = None

    def _calib_tick(self):
        st = self.engine.status
        frame = self.engine.preview
        if frame is not None:
            self._photo = ImageTk.PhotoImage(Image.fromarray(frame))
            self.calib_img.config(image=self._photo)
        px = st["hand_px"]
        if not px:
            size = "No hand detected"
        else:
            size = f"Hand size {px:.0f} px: " + ("good" if px >= 35 else "too small, move closer")
        light = st["brightness"]
        light_txt = "Too dark" if light < 60 else ("Too bright" if light > 200 else "Good lighting")
        self.calib_info.config(text=T.rtl(f"{size}     {light_txt}     {POSE_NAMES.get(st['pose'], '')}"))

    # ---- lifecycle -------------------------------------------------------------
    def quit(self):
        self.tray.stop()
        self.root.quit()

    def run(self):
        self.tray.run_detached()
        self.root.after(50, self.tick)
        first = self.cfg.get("first_run_wizard", True) and not (personal.PROFILE_DIR / "model.json").exists()
        if first:                                       # no personal model yet: train first
            self.root.after(800, self.open_wizard, wizard.plan())
        elif self.cfg.get("show_guide", True):
            self.root.after(600, self.open_guide)
        if self.seconds:
            self.root.after(int(self.seconds * 1000), self.quit)
        self.root.mainloop()
