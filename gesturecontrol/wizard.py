"""Training wizard: records the user's own hand for every gesture, trains the
personal model and shows how well each gesture is recognized.

Session is pure and time-injected (tested in tests/test_wizard.py); Wizard is
the Tk window around it. The engine keeps the camera: while the wizard runs it
hands every frame's landmarks to Session.feed instead of running gestures.
Only numbers are recorded (landmarks, face boxes, colour histograms).
"""
import copy
import json
import logging
import threading
import time
import tkinter as tk

from PIL import Image, ImageTk

from . import personal
from . import theme as T
from . import userlock
from .classifier import anchor, hand_size
from .guide import glyph_image

log = logging.getLogger("gc.wizard")

# key -> (static?, name, instruction, glyphs)
GESTURES = {
    "open": (True, "Open palm", "Open palm facing the camera; hold still.", ["✋"]),
    "fist": (True, "Fist", "Close your hand into a fist and hold still.", ["✊"]),
    "thumb_up": (True, "Thumbs up", "Thumb up, other fingers curled.", ["👍"]),
    "pen": (True, "Pen pose", "Thumb and index fingertips together, ring and little fingers bent.", ["🤏"]),
    "point_up": (True, "Point up", "Only the index finger extended, pointing up.", ["☝"]),
    "point_right": (True, "Point right", "Point your index finger to your right.", ["👉"]),
    "point_left": (True, "Point left", "Point your index finger to your left.", ["👈"]),
    "victory": (True, "Victory (V)", "Index and middle fingers extended, the rest curled.", ["✌"]),
    "flick": (False, "Fist, then quick open", "After the beep: make a fist, then open it quickly, once.", ["✊", "<", "✋"]),
    "grab_down": (False, "Grab and pull down", "Open palm, quickly make a fist and pull the fist down.", ["✋", "<", "✊", "⬇"]),
    "grab_up": (False, "Grab and lift up", "Open palm, quickly make a fist and lift the fist up.", ["✋", "<", "✊", "⬆"]),
    # swipe and scroll: the user moves the way that feels right; the direction is learned
    "swipe_right": (False, "Thumbs-up swipe for next slide", "Give a thumbs up and swipe your hand quickly sideways, in whichever direction feels "
                    "natural for \"next slide\". Just make sure next and previous go in opposite directions.", ["👍", "<>"]),
    "swipe_left": (False, "Thumbs-up swipe for previous slide", "Same as the previous step, but in the opposite direction (for \"previous slide\").",
                   ["👍", "<>"]),
    "scroll_up": (False, "Scroll to top of page", "Show the V sign, wait a moment, then move your hand up or down; "
                  "whichever direction feels natural for \"scroll up\".", ["✌", "^v"]),
    "scroll_down": (False, "Scroll down the page", "Same as the previous step, but in the opposite direction (for \"scroll down\").",
                    ["✌", "^v"]),
}
ORDER = personal.STATIC + personal.DYNAMIC
def rounds(cfg):
    """Round labels with the distances from the config (wizard_near_m / wizard_far_m)."""
    n0, n1 = cfg.get("wizard_near_m", [0.5, 1.0])
    f0, f1 = cfg.get("wizard_far_m", [2.0, 3.0])
    return {"near": f"Near: about {fa_m(n0)} to {fa_m(n1)} m from the camera",
            "far": f"Far: about {fa_m(f0)} to {fa_m(f1)} m from the camera"}


def fa_m(v):
    return fa(f"{v:g}")
NAME = {k: v[1] for k, v in GESTURES.items()}
NAME[personal.NONE] = "No gesture"
NAME["other"] = "Other gesture"

COUNTDOWN_S, REST_S = 3.0, 0.9
REP_S = {True: 1.6, False: 2.4}         # static hold / one moving gesture after "now!"
PREP_S = 1.4                            # moving gestures: "get ready" before "now!", recorded too
START = {"flick": "fist", "grab_down": "open palm", "grab_up": "open palm", "swipe_right": "thumbs up",
         "swipe_left": "thumbs up", "scroll_up": "V sign", "scroll_down": "V sign"}
ENROLL_S = 5.0
NEG_CHUNK_S = 3.0


def fa(n):
    """Number as text (kept as a hook for localized digits)."""
    return str(n)


def plan(gestures=ORDER, enroll=True, negative=True, rounds=("near", "far")):
    """Ordered steps: enrollment, every gesture near, the negative part, walk back, every gesture far."""
    steps = [("enroll", None)] if enroll else []
    for i, rnd in enumerate(rounds):
        if i:
            steps.append(("move", rnd))           # waits for the user to step back
        steps += [(g, rnd) for g in gestures]
        if negative and i == 0:
            steps.append(("negative", rnd))
    return steps


class Session:
    """Wizard state over time. feed() frames from the engine, tick() the clock.

    phase: idle -> countdown -> record -> rest -> record ... -> next step;
    "wait" on a move step until go(); "done" at the end."""

    def __init__(self, steps, reps=5, negative_s=40.0, hand="right"):
        self.steps, self.reps, self.negative_s, self.hand = steps, reps, negative_s, hand
        self.i, self.rep = -1, 0
        self.out = []            # finished reps: personal dataset rows
        self.sigs = []           # face signatures for enrollment
        self.hand_stats = []     # (hand-face distance, hand size) in face widths
        self.events = []         # "step" / "wait" / "beep_start" / "beep_end" / "done" for the UI
        self.cur = None
        self.phase, self.until = "idle", 0.0

    @property
    def step(self):
        return self.steps[self.i] if 0 <= self.i < len(self.steps) else (None, None)

    def start(self, t):
        self._next(t)

    def go(self, t):
        """The user pressed 'ready' on a waiting step."""
        if self.phase == "wait":
            self._next(t)

    def skip(self, t):
        self.cur = None
        self._next(t)

    def _next(self, t):
        self.i += 1
        self.rep = 0
        if self.i >= len(self.steps):
            self.phase = "done"
            self.events.append("done")
            return
        self.events.append("step")
        if self.step[0] == "move":
            self.phase = "wait"
            self.events.append("wait")
        else:
            self.phase, self.until = "countdown", t + COUNTDOWN_S

    def duration(self):
        kind = self.step[0]
        if kind == "enroll":
            return ENROLL_S
        if kind == "negative":
            return self.negative_s
        return REP_S[GESTURES[kind][0]]

    def total_reps(self):
        return 1 if self.step[0] in ("enroll", "negative") else self.reps

    def moving(self):
        return self.step[0] in GESTURES and not GESTURES[self.step[0]][0]

    def tick(self, t):
        if self.phase == "prep" and t >= self.until:   # "now!"
            self.phase, self.until = "record", t + self.duration()
            self.cur["t0"] = t
            self.cur["frames"] = [[round(f[0] - (t - self.cur["prep_t"]), 3)] + f[1:] for f in self.cur["frames"]]
            self.events.append("beep_start")
        elif self.phase == "countdown" and t >= self.until:
            self._begin_rep(t)
        elif self.phase == "record" and t >= self.until:
            self._end_rep()
            self.rep += 1
            if self.rep >= self.total_reps():
                self._next(t)
            else:
                self.phase, self.until = "rest", t + (0.3 if self.moving() else REST_S)
        elif self.phase == "rest" and t >= self.until:
            self._begin_rep(t)

    def _begin_rep(self, t):
        kind, rnd = self.step
        self.cur = {"g": kind, "round": rnd, "t0": t, "prep_t": t, "frames": []}
        if self.moving():
            # recorded from here on: a gesture made a little early is still inside;
            # frame times end up relative to "now!" (negative while getting ready)
            self.phase, self.until = "prep", t + PREP_S
            self.events.append("beep_ready")
        else:
            self.phase, self.until = "record", t + self.duration()
            self.events.append("beep_start")

    def _end_rep(self):
        self.events.append("beep_end")
        cur, self.cur = self.cur, None
        if cur is None or cur["g"] == "enroll":
            return
        kind, rnd = cur["g"], cur["round"]
        if kind == "negative":                    # cut into short pieces: LORO folds
            k, chunk = 0, []
            for f in cur["frames"]:
                if chunk and f[0] - chunk[0][0] >= NEG_CHUNK_S:
                    self.out.append(self._row(personal.NONE, rnd, k, chunk))
                    k, chunk = k + 1, []
                chunk.append(f)
            if chunk:
                self.out.append(self._row(personal.NONE, rnd, k, chunk))
            return
        rep = self.rep + (self.reps if rnd == "far" else 0)
        self.out.append(self._row(kind, rnd, rep, cur["frames"]))

    def _row(self, g, rnd, rep, frames):
        return {"g": g, "round": rnd, "rep": rep, "hand": self.hand, "src": "wizard", "frames": frames}

    def feed(self, fr):
        """fr: the engine's capture dict {t, hands, faces, sig}."""
        cur = self.cur
        if self.phase not in ("record", "prep") or cur is None:
            return
        hands = fr["hands"]
        lm = max(hands, key=lambda c: hand_size(c[0]))[0] if hands else None   # the nearest hand
        faces = fr.get("faces") or []
        if cur["g"] == "enroll":
            if fr.get("sig") is not None:
                self.sigs.append(fr["sig"])
            return
        face = None
        if lm is not None and faces:
            a, s = anchor(lm), hand_size(lm)
            best = min(faces, key=lambda f: userlock.hand_face(a, s, f)[0])
            self.hand_stats.append(userlock.hand_face(a, s, best))
            face = [round(v, 1) for v in best[:4]]
        cur["frames"].append([round(fr["t"] - cur["t0"], 3),
                              [[round(x, 1), round(y, 1)] for x, y in lm] if lm else None, face])

    def seen_share(self):
        """Share of frames with a hand in the current repetition (for the live hint)."""
        if self.cur is None or not self.cur["frames"]:
            return None
        fr = self.cur["frames"]
        return sum(f[1] is not None for f in fr) / len(fr)


def merge(dataset, new_rows):
    """Replace the wizard rows of every re-recorded gesture with the new ones."""
    redo = {r["g"] for r in new_rows}
    keep = [r for r in dataset.get("reps", []) if not (r["g"] in redo and r.get("src") == "wizard")]
    return {"version": 1, "reps": keep + new_rows}


# ---- Tk window --------------------------------------------------------------------
def beep(kind):
    import winsound

    def run():
        try:
            {"beep_start": lambda: winsound.Beep(1046, 160), "beep_ready": lambda: winsound.Beep(523, 90)}.get(
                kind, lambda: winsound.Beep(660, 70))()
        except RuntimeError:
            pass
    threading.Thread(target=run, daemon=True).start()


def pct(v):
    return "-" if v is None else fa(f"{v:.0f}") + "%"


class Wizard:
    """steps: plan(...). on_done(trained: bool) once the window closes."""

    W, H = 1000, 720

    def __init__(self, root, cfg, engine, steps, on_done, import_path=None):
        self.cfg, self.engine, self.on_done, self.import_path = cfg, engine, on_done, import_path
        hand = cfg["hand"] if cfg["hand"] in ("right", "left") else "right"
        self.s = Session(steps, reps=int(cfg.get("wizard_reps", 5)),
                         negative_s=float(cfg.get("wizard_negative_s", 40)), hand=hand)
        self.only_enroll = all(k == "enroll" for k, _ in steps)
        log.info("wizard open: %d steps, %d reps per round", len(steps), self.s.reps)
        w = self.win = tk.Toplevel(root)
        w.title("GestureControl - Gesture training")
        w.configure(bg=T.PAPER)
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        ww, wh = min(self.W, sw - 40), min(self.H, sh - 80)
        w.geometry(f"{ww}x{wh}+{(sw - ww) // 2}+{max((sh - wh) // 2 - 20, 0)}")
        w.attributes("-topmost", True)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.photos, self.result, self.training, self.trained = {}, None, False, False
        self._build()
        engine.capture_faces = any(k == "enroll" for k, _ in steps)
        engine.capture = self.s.feed
        engine.calibrating = True
        self._intro()
        self.win.after(50, self.tick)

    def _build(self):
        w = self.win
        top = tk.Frame(w, bg=T.PAPER)
        top.pack(fill="x", padx=28, pady=(18, 4))
        self.counter = tk.Label(top, text="", font=T.font(11), bg=T.PAPER, fg=T.MUTED)
        self.counter.pack(anchor="w")
        self.title = tk.Label(top, text="", font=T.font(24, True), bg=T.PAPER, fg=T.INK)
        self.title.pack(anchor="w")
        self.how = tk.Label(top, text="", font=T.font(13), bg=T.PAPER, fg=T.MUTED, justify="left")
        self.how.pack(anchor="w", pady=(2, 0))
        self.mid = tk.Frame(w, bg=T.PAPER)
        self.mid.pack(fill="x", padx=28, pady=10)
        self.sample = tk.Label(self.mid, bg=T.PAPER)
        self.cam = tk.Label(self.mid, bg="black")
        self.cam.pack(side="left")
        self.sample.pack(side="left", padx=(24, 0))
        self.big = tk.Label(w, text="", font=T.font(30, True), bg=T.PAPER, fg=T.INK)
        self.big.pack(pady=(4, 2))
        self.bar = tk.Canvas(w, height=14, bg=T.tint(T.INK, 0.85), highlightthickness=0)
        self.bar.pack(fill="x", padx=28)
        self.bar_fill = self.bar.create_rectangle(0, 0, 0, 14, fill=T.ARMED, outline="")
        self.hint = tk.Label(w, text="", font=T.font(11), bg=T.PAPER, fg=T.MUTED)
        self.hint.pack(pady=(4, 0))
        row = tk.Frame(w, bg=T.PAPER)
        row.pack(fill="x", padx=28, pady=12, side="bottom")
        self.main_btn = tk.Button(row, text="", width=16, font=T.font(12, True), relief="flat", bg=T.INK, fg="white",
                                  activebackground=T.shade(T.INK, 0.2), activeforeground="white",
                                  command=self.main_action)
        self.main_btn.pack(side="left", padx=4)
        self.skip_btn = tk.Button(row, text=T.rtl("Skip this step"), width=16, font=T.font(11), relief="flat",
                                  command=lambda: self.s.skip(time.monotonic()))
        self.skip_btn.pack(side="left", padx=4)
        tk.Button(row, text=T.rtl("Cancel"), width=10, font=T.font(11), relief="flat",
                  command=self.close).pack(side="right", padx=4)

    def _set(self, title, how="", counter=""):
        self.title.config(text=T.rtl(title))
        self.how.config(text=T.wrap(how, T.font(13), 880))
        self.counter.config(text=T.rtl(counter))

    def _glyph(self, glyphs, color):
        key = (tuple(glyphs), color)
        if key not in self.photos:
            self.photos[key] = ImageTk.PhotoImage(glyph_image(glyphs, color, height=120))
        self.sample.config(image=self.photos[key])

    def _intro(self):
        if self.only_enroll:
            self._set("User enrollment", "Stand in front of the camera so the system can recognize you by the colour of your clothes. No photo is saved.")
        else:
            n = sum(1 for k, _ in self.s.steps if k in GESTURES)
            self._set("Gesture training", f"Perform each gesture {fa(self.s.reps)} times up close and {fa(self.s.reps)} times from farther away, "
                      "once per beep. Only hand-landmark numbers are saved, never images.", f"{fa(n)} gesture steps")
        self._glyph(["✋"], T.ARMED)
        self.main_btn.config(text=T.rtl("Start"), state="normal")
        self.skip_btn.config(state="disabled")

    def main_action(self):
        t = time.monotonic()
        if self.s.phase == "idle":
            self.s.start(t)
            self.skip_btn.config(state="normal")
        elif self.s.phase == "wait":
            self.s.go(t)
        elif self.s.phase == "done" and not self.training:
            self.close()

    def tick(self):
        if self.win is None:
            return
        t = time.monotonic()
        self.s.tick(t)
        for e in self.s.events:
            if e.startswith("beep"):
                beep(e)
            elif e == "done":
                self._finish()
        self.s.events.clear()
        frame = self.engine.preview
        if frame is not None and self.s.phase != "done":
            self._photo = ImageTk.PhotoImage(Image.fromarray(frame))
            self.cam.config(image=self._photo)
        if self.s.phase not in ("idle", "done"):
            self._show_step(t)
        if self.training and self.result is not None:
            self.training = False
            self._results(*self.result)
        self.win.after(50, self.tick)

    def _show_step(self, t):
        s = self.s
        kind, rnd = s.step
        steps = [x for x, _ in s.steps if x != "move"]
        k = sum(1 for x, _ in s.steps[:s.i + 1] if x != "move")
        counter = f"Step {fa(k)} of {fa(len(steps))}" + (f"  •  {rounds(self.cfg)[rnd]}" if rnd else "")
        if s.phase == "wait":
            self._set("Step back now", f"Move about {fa_m(self.cfg.get('wizard_far_m', [2.0, 3.0])[0])} to "
                      f"{fa_m(self.cfg.get('wizard_far_m', [2.0, 3.0])[1])} m away from the camera, "
                      "face the camera and press \"I'm ready\".",
                      counter)
            self._glyph(["🚶"], T.READY)
            self.big.config(text="")
            self.main_btn.config(text=T.rtl("I'm ready"), state="normal")
            self._bar(0)
            return
        self.main_btn.config(state="disabled")
        if kind == "enroll":
            self._set("User enrollment", "Face the camera for 5 seconds; keep your face and upper body in the frame.", counter)
            self._glyph(["🧍"], T.READY)
        elif kind == "negative":
            self._set("Everyday movement, no gestures",
                      f"For {fa(int(s.negative_s))} seconds do what you normally do: type, use the mouse, talk with your hands, "
                      "pick up a cup, touch your face. This step reduces accidental actions.", counter)
            self._glyph(["⌨", "🖱", "☕"], T.OFF)
        else:
            static, name, how, glyphs = GESTURES[kind]
            self._set(f"Now do the \"{name}\" gesture", how, counter)
            self._glyph(glyphs, T.ARMED if static else T.SCROLL)
        left = max(s.until - t, 0.0)
        if s.phase == "countdown":
            self.big.config(text=T.rtl(f"Get ready… {fa(int(left) + 1)}"), fg=T.CONFIRM)
            self._bar(0)
        elif s.phase == "record":
            reps = s.total_reps()
            label = f"● Recording  {fa(s.rep + 1)} of {fa(reps)}" if reps > 1 else f"● Recording  {fa(int(left) + 1)} s"
            if s.moving():
                label = f"Now!  {fa(s.rep + 1)} of {fa(reps)}"
            self.big.config(text=T.rtl(label), fg=T.LASER)
            self._bar((s.rep + 1 - left / s.duration()) / reps)
            share = s.seen_share()
            if kind == "enroll":
                self.hint.config(text=T.rtl(f"Face detected: {fa(len(s.sigs))} frames"), fg=T.MUTED)
            elif kind != "negative" and share is not None and share < 0.5:
                self.hint.config(text=T.rtl("No hand detected; bring your hand in front of the camera"), fg=T.LASER)
            else:
                self.hint.config(text="")
        elif s.phase == "prep":
            self.big.config(text=T.rtl(f"Get ready: {START[kind]}… {fa(int(left) + 1)}"), fg=T.CONFIRM)
            self._bar(s.rep / s.total_reps())
        elif s.phase == "rest":
            self.big.config(text=T.rtl("Relax"), fg=T.ARMED)
            self._bar(s.rep / s.total_reps())

    def _bar(self, frac):
        self.bar.coords(self.bar_fill, 0, 0, int(self.bar.winfo_width() * min(max(frac, 0.0), 1.0)), 14)

    def _release_engine(self):
        self.engine.capture = None
        self.engine.capture_faces = False
        self.engine.calibrating = False
        self.engine.preview = None

    def _finish(self):
        self._release_engine()
        self.skip_btn.config(state="disabled")
        self.hint.config(text="")
        problem = self._save_user()
        if self.only_enroll:
            self._set("Done")
            self.big.config(text=T.rtl(problem or "User enrolled"), fg=T.LASER if problem else T.ARMED)
            self.engine.reload_profile()
            self.main_btn.config(text=T.rtl("Close"), state="normal")
            return
        self._set("Training the model…", "Please wait a few seconds." + (f" {problem}" if problem else ""))
        self.big.config(text="")
        self.training = True
        threading.Thread(target=self._train, args=(self.s.out,), daemon=True, name="train").start()

    def _save_user(self):
        """Enrollment -> profile/user.json (numbers only). Returns a problem text or ''."""
        path = personal.PROFILE_DIR / "user.json"
        try:
            if any(k == "enroll" for k, _ in self.s.steps):
                prof = userlock.enroll(self.s.sigs, self.s.hand_stats)
            else:
                prof = userlock.add_hand_stats(json.loads(path.read_text(encoding="utf-8")), self.s.hand_stats)
        except (OSError, json.JSONDecodeError):
            return ""
        except ValueError:
            return "Your face was not seen long enough; the user lock was not enabled."
        personal.save_json(prof, path)
        return ""

    def _train(self, rows):
        try:
            ds = merge(personal.load_dataset(), rows)
            personal.save_json(ds, personal.PROFILE_DIR / "recordings.json")
            extra = personal.import_recording(self.import_path) if self.import_path else []
            model, report = personal.train(ds, copy.deepcopy(self.cfg), extra_reps=extra)
            personal.save_model(model, report)
            self.result = (report, None)
        except Exception as e:                       # shown to the user, details in the log
            log.exception("training failed")
            self.result = (None, str(e))

    def _results(self, report, error):
        for wdg in (self.mid, self.bar, self.hint, self.big):
            wdg.pack_forget()
        if error:
            self._set("Training failed", "There was not enough data or an error occurred. Try again; details are in the log.")
            self.main_btn.config(text=T.rtl("Close"), state="normal")
            return
        self.trained = True
        self.engine.reload_profile()
        model = {"knn": "nearest neighbour", "mlp": "small neural network"}[report["model"]]
        self._set("Training results", f"Selected model: {model}. Accuracies use leave-one-repetition-out validation, "
                  "i.e. they are measured on repetitions the model did not see during training.")
        self.skip_btn.pack_forget()
        ResultsView(self.win, report, self.redo).frame.pack(fill="both", expand=True, padx=28, pady=6)
        self.main_btn.config(text=T.rtl("Save and finish"), state="normal")

    def redo(self, gesture):
        """Re-record one weak gesture (or a list of them) straight from the results."""
        root, cfg, engine, on_done, imp = self.win.master, self.cfg, self.engine, self.on_done, self.import_path
        self.close(notify=False)
        gestures = [gesture] if isinstance(gesture, str) else list(gesture)
        Wizard(root, cfg, engine, plan(gestures, enroll=False, negative=False), on_done, imp)

    def close(self, notify=True):
        self._release_engine()
        if self.win is not None:
            log.info("wizard closed: step %d/%d phase=%s trained=%s", self.s.i + 1, len(self.s.steps), self.s.phase,
                     self.trained)
            self.win.destroy()
            self.win = None
            if notify:
                self.on_done(self.trained)


class ResultsView:
    """Per-gesture accuracy (before / after training), confusion matrices, advice."""

    def __init__(self, parent, report, redo):
        f = self.frame = tk.Frame(parent, bg=T.PAPER)
        canvas = tk.Canvas(f, bg=T.PAPER, highlightthickness=0)
        sb = tk.Scrollbar(f, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=T.PAPER)
        wid = canvas.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: (canvas.coords(wid, 0, 0), canvas.itemconfigure(wid, width=e.width)))
        parent.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))

        st, dy = report["static"], report["dynamic"]
        rows = [(g, st["before"].get(g), st["after"].get(g)) for g in personal.STATIC]
        rows += [(g, dy["before"].get(g), dy["after"].get(g)) for g in personal.DYNAMIC]
        table = tk.Frame(inner, bg=T.PAPER)
        table.pack(anchor="w")
        for c, head in enumerate(("Gesture", "Before (generic rules)", "After (personal model)", "")):
            tk.Label(table, text=T.rtl(head), font=T.font(11, True), bg=T.PAPER, fg=T.INK).grid(
                row=0, column=c, sticky="w", padx=10, pady=(0, 4))
        r = 1
        for g, before, after in rows:
            if after is None and before is None:
                continue
            ok = after is not None and after >= 90
            tk.Label(table, text=T.rtl(NAME[g]), font=T.font(11), bg=T.PAPER, fg=T.INK).grid(
                row=r, column=0, sticky="w", padx=10)
            tk.Label(table, text=pct(before), font=T.font(11), bg=T.PAPER, fg=T.MUTED).grid(row=r, column=1, padx=10)
            tk.Label(table, text=pct(after), font=T.font(11, True), bg=T.PAPER,
                     fg=T.ARMED if ok else T.LASER).grid(row=r, column=2, padx=10)
            if not ok and after is not None:
                tk.Button(table, text=T.rtl("Re-record"), font=T.font(10), relief="flat", bg=T.tint(T.LASER, 0.8),
                          command=lambda g=g: redo(g)).grid(row=r, column=3, padx=10, pady=1)
            r += 1
        neg = st["after"].get(personal.NONE)
        if neg is not None:
            self._line(inner, f"Everyday movements correctly recognized as \"No gesture\": {pct(neg)}", T.MUTED)
        if dy.get("fp_per_min") is not None:
            self._line(inner, f"False actions during everyday movement, even while armed: {fa(dy['fp_per_min'])} per minute",
                       T.MUTED)
        advice = [f"\"{NAME.get(a, a)}\" was confused with \"{NAME.get(b, b)}\" in {fa(share)}% of cases. Re-record both "
                  "more clearly, or turn one of them off in the gestures menu." for a, b, share in report.get("similar", [])]
        advice += [f"Accuracy for \"{NAME.get(g, g)}\" is {pct(acc)}, below 90%; press \"Re-record\"."
                   for g, acc in report.get("weak", [])]
        for line in advice or ["All gestures are above 90%."]:
            self._line(inner, line, T.INK)
        weak = [g for g, _ in report.get("weak", [])]
        if weak:
            tk.Button(inner, text=T.rtl(f"Re-record all gestures below 90% ({fa(len(weak))})"), font=T.font(11, True),
                      relief="flat", bg=T.LASER, fg="white", command=lambda: redo(weak)).pack(anchor="w", pady=(8, 0))
        for part, title in (("static", "Confusion matrix: static poses"), ("dynamic", "Confusion matrix: moving gestures")):
            if report[part].get("confusion"):
                tk.Label(inner, text=T.rtl(title), font=T.font(13, True), bg=T.PAPER, fg=T.INK).pack(
                    anchor="w", pady=(14, 2))
                self._line(inner, "Each row: the gesture you performed; each column: what was recognized (percent).", T.MUTED)
                matrix(inner, report[part]["confusion"]).pack(anchor="w")

    @staticmethod
    def _line(parent, text, color):
        tk.Label(parent, text=T.wrap(text, T.font(11), 860), font=T.font(11), bg=T.PAPER, fg=color,
                 justify="left").pack(anchor="w", pady=(6, 0))


def matrix(parent, conf):
    """Rows: what was performed; columns: what was recognized."""
    rows = list(conf)
    cols = rows + [n for n in (personal.NONE, "other") if n not in rows and any(r.get(n) for r in conf.values())]
    cell, head = 44, 130
    W, H = head + cell * len(cols), head + cell * len(rows)
    cv = tk.Canvas(parent, width=W + 4, height=H + 4, bg=T.PAPER, highlightthickness=0)
    for j, c in enumerate(cols):
        x = head + (j + 0.5) * cell
        cv.create_text(x, head - 6, text=NAME.get(c, c), angle=90, anchor="w", font=T.font(9), fill=T.MUTED)
    for i, rname in enumerate(rows):
        y = head + (i + 0.5) * cell
        cv.create_text(head - 6, y, text=NAME.get(rname, rname), anchor="e", font=T.font(9), fill=T.INK)
        tot = sum(conf[rname].values()) or 1
        for j, c in enumerate(cols):
            v = conf[rname].get(c, 0) / tot
            x0 = head + j * cell
            color = T.tint(T.ARMED if c == rname else T.LASER, 1 - min(v * 1.2, 1.0) * 0.85) if v else T.PAPER
            cv.create_rectangle(x0 + 1, head + i * cell + 1, x0 + cell - 1, head + (i + 1) * cell - 1,
                                fill=color, outline=T.tint(T.INK, 0.9))
            if v:
                cv.create_text(x0 + cell / 2, y, text=fa(round(v * 100)), font=T.font(9, c == rname), fill=T.INK)
    return cv
