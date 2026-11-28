"""Gesture guide window: every hand shape, what it does in each app, and a live
highlight of the rows that match the shape the camera sees right now.

Each section has the colour the status indicator shows in that situation, so
the guide and the overlay speak the same language."""
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import theme as T

EMOJI_FONT = r"C:\Windows\Fonts\seguiemj.ttf"

# (section title, colour, [(glyphs, pose that lights the row, name, how, result)])
# glyphs are drawn left-to-right; "<" = then, "<>" = horizontal swipe, "^v" = up/down
SECTIONS = [
    ("Getting started", T.ARMED, [
        (["✋"], "open", "Arm the system",
         "Open palm facing the camera, held still for half a second. The indicator turns green.",
         "3 seconds to make a gesture; every successful gesture extends it"),
        (["🖐"], None, "Live hand pointer",
         "Once armed, a dot with a hand skeleton follows your hand on every screen. It is display only and "
         "does not click. When you are not armed it is a dim blue dot.",
         "You always know where your hand is on screen"),
        (["📱"], None, "Phone camera over USB",
         "Connect the phone (USB debugging on); the camera switches automatically. The first time: image "
         "orientation, 9-point calibration and training. During calibration move your whole hand, not just your finger.",
         "Settings: tray > Camera"),
    ]),
    ("PowerPoint presentations", T.READY, [
        (["👉", "👈"], "point", "Point right or left",
         "Point your index finger to the right or left. Hold it to keep advancing.",
         "Next / previous slide"),
        (["👍", "<>"], "thumb_up", "Thumbs up and horizontal move",
         "Thumb out, then swipe your hand quickly to the right or left.", "Next / previous slide"),
        (["✊", "<", "✋"], "fist", "Fist, then quick open",
         "Edit mode only. This gesture is ignored during a slideshow.", "Start the slideshow"),
        (["✊"], "fist", "Hold a fist, 1 second",
         "During a slideshow, hold the fist still until the ring fills.", "Black screen; repeat = back"),
        (["☝"], "point", "Index finger pointing up",
         "During a slideshow: only the index finger extended, pointing up. Aim with your palm.",
         "Laser pointer; curl your finger to turn it off"),
        (["✋", "<", "✊", "⬇"], "fist", "Grab and pull down",
         "During a slideshow: open palm, quickly make a fist and pull it down.", "End the slideshow (Esc)"),
    ]),
    ("Samsung Notes", T.CONFIRM, [
        (["✊", "<", "👍"], "fist", "Fist for 2 seconds, then thumbs up",
         "Give a thumbs up within 3 seconds of the message. Works only inside an open note.",
         "Clear the page; Ctrl+Z restores it"),
        (["✌", "^v"], "victory", "Scroll, maximize / minimize window, mouse mode",
         "Same as in all apps (below).", "The same general gestures"),
    ]),
    ("All apps (and PowerPoint in edit mode)", T.SCROLL, [
        (["✌", "^v"], "victory", "Victory sign and up / down move",
         "Hold the V sign and move your hand up or down. Off during a slideshow.",
         "Scroll; the farther you move, the faster"),
        (["✊", "<", "✋"], "fist", "Fist, then quick open",
         "In PowerPoint edit mode this starts the slideshow.", "Maximize window; repeat = previous size"),
        (["✋", "<", "✊", "⬇"], "fist", "Grab and pull down",
         "Open palm, quickly make a fist and pull it down about a palm's width.", "Minimize window"),
        (["✋", "<", "✊", "⬆"], "fist", "Grab and lift up",
         "The same gesture, upwards. Or use the tray menu.", "Restore the last minimized window"),
    ]),
    ("Mouse mode", T.MOUSE, [
        (["🤏"], "pen", "Pen pose, half a second",
         "Thumb and index fingertips together, other fingers bent.", "Enter mouse mode"),
        (["🖐"], None, "Move your whole hand",
         "Spread your fingers slightly and move your hand. The mouse pointer goes where the live pointer "
         "shows (more accurate after the 9-point calibration).", "Pointer movement"),
        (["🤏"], "pen", "Tap thumb and index together",
         "One short tap; hold them together to drag.", "Left click / drag"),
        (["✋"], "open", "Open palm, half a second",
         "Or move your hand out of the frame for 2 seconds.", "Leave mouse mode"),
    ]),
]

POSE_NAMES = {"open": "✋ Open palm", "fist": "✊ Fist", "thumb_up": "👍 Thumbs up", "pen": "🤏 Pen",
              "point": "☝ Pointing", "victory": "✌ Victory", "mouse": "🖱 Mouse",
              "other": "Unknown shape"}


def glyph_image(glyphs, color, height=64):
    """Hand emoji on a soft pill in the section colour, laid out left-to-right."""
    try:
        font = ImageFont.truetype(EMOJI_FONT, 40)
    except OSError:
        font = None
    cells = [{"<": 22, "<>": 34, "^v": 26}.get(g, 52) for g in glyphs]
    width = max(sum(cells) + 24, height)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, height - 1), radius=height // 2, fill=T.tint(color, 0.82))
    x, mid, ink = 12, height // 2, T.shade(color, 0.35)
    for g, w in zip(glyphs, cells):
        if g == "<":                                    # "then": arrow to the next (right) glyph
            d.line((x + 5, mid, x + w - 5, mid), fill=ink, width=3)
            d.polygon([(x + w - 3, mid), (x + w - 10, mid - 5), (x + w - 10, mid + 5)], fill=ink)
        elif g == "<>":
            d.line((x + 4, mid, x + w - 4, mid), fill=ink, width=3)
            d.polygon([(x + 2, mid), (x + 9, mid - 5), (x + 9, mid + 5)], fill=ink)
            d.polygon([(x + w - 2, mid), (x + w - 9, mid - 5), (x + w - 9, mid + 5)], fill=ink)
        elif g == "^v":
            cx = x + w // 2
            d.line((cx, mid - 16, cx, mid + 16), fill=ink, width=3)
            d.polygon([(cx, mid - 19), (cx - 5, mid - 11), (cx + 5, mid - 11)], fill=ink)
            d.polygon([(cx, mid + 19), (cx - 5, mid + 11), (cx + 5, mid + 11)], fill=ink)
        elif font is not None:
            d.text((x + w // 2, mid + 2), g, font=font, embedded_color=True, anchor="mm")
        x += w
    return img


class Guide:
    def __init__(self, root, cfg, status, on_close, on_save):
        self.cfg, self.status, self.on_close, self.on_save = cfg, status, on_close, on_save
        w = self.win = tk.Toplevel(root)
        w.title("GestureControl - Gesture guide")
        w.configure(bg=T.PAPER)
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        gw, gh = min(780, sw - 80), min(640, sh - 120)
        w.geometry(f"{gw}x{gh}+{(sw - gw) // 2}+{max((sh - gh) // 2 - 30, 10)}")
        w.minsize(640, 480)
        w.protocol("WM_DELETE_WINDOW", self.close)

        head = tk.Frame(w, bg=T.PAPER)
        head.pack(fill="x", padx=28, pady=(22, 6))
        tk.Label(head, text=T.rtl("Gestures"), font=T.font(22, True), bg=T.PAPER, fg=T.INK).pack(anchor="w")
        tk.Label(head, text=T.wrap("First show your open palm until the indicator turns green, then make a gesture. "
                                   "Rows that match your current hand shape light up.", T.font(11), 700),
                 font=T.font(11), bg=T.PAPER, fg=T.MUTED, justify="left").pack(anchor="w", pady=(2, 8))
        self.live = tk.Label(head, text="", font=T.font(11, True), bg=T.PAPER, fg=T.INK)
        self.live.pack(anchor="w")

        body = tk.Frame(w, bg=T.PAPER)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg=T.PAPER, highlightthickness=0)
        sb = tk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(self.canvas, bg=T.PAPER)
        win_id = self.canvas.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

        def fit(e):
            self.canvas.coords(win_id, 0, 0)
            self.canvas.itemconfigure(win_id, width=e.width)
        self.canvas.bind("<Configure>", fit)
        w.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))

        self.rows, self.photos, self.shown = [], [], object()
        for title, color, items in SECTIONS:
            sec = tk.Frame(inner, bg=T.PAPER)
            sec.pack(fill="x", padx=(16, 28), pady=(18, 4))
            tk.Frame(sec, bg=color, width=5, height=26).pack(side="left", padx=(0, 10))
            tk.Label(sec, text=T.rtl(title), font=T.font(15, True), bg=T.PAPER, fg=T.INK).pack(side="left")
            for item in items:
                self._row(inner, color, *item)

        foot = tk.Frame(w, bg=T.PAPER)
        foot.pack(fill="x", padx=28, pady=12)
        self.show_var = tk.BooleanVar(value=cfg.get("show_guide", True))
        tk.Checkbutton(foot, text=T.rtl("Show this guide when the app starts"), variable=self.show_var,
                       font=T.font(10), bg=T.PAPER, activebackground=T.PAPER,
                       command=self._toggle_show).pack(side="left")
        tk.Button(foot, text=T.rtl("Close"), font=T.font(11), width=10, relief="flat", bg=T.INK, fg="white",
                  activebackground=T.shade(T.INK, 0.2), activeforeground="white",
                  command=self.close).pack(side="right")

    def _row(self, parent, color, glyphs, pose, name, how, result):
        row = tk.Frame(parent, bg=T.PAPER)
        row.pack(fill="x", padx=(16, 28), pady=3)
        strip = tk.Frame(row, bg=T.PAPER, width=4)
        strip.pack(side="left", fill="y")
        photo = ImageTk.PhotoImage(glyph_image(glyphs, color))
        self.photos.append(photo)
        icon = tk.Label(row, image=photo, bg=T.PAPER)
        icon.pack(side="left", padx=(14, 8), pady=6)
        text = tk.Frame(row, bg=T.PAPER)
        text.pack(side="left", fill="x", expand=True)
        l1 = tk.Label(text, text=T.rtl(name), font=T.font(12, True), bg=T.PAPER, fg=T.INK, anchor="w")
        l1.pack(fill="x")
        l2 = tk.Label(text, text=T.wrap(how, T.font(10), 360), font=T.font(10), bg=T.PAPER, fg=T.MUTED, anchor="w",
                      justify="left")
        l2.pack(fill="x")
        res = tk.Label(row, text=T.wrap(result, T.font(11, True), 230), font=T.font(11, True), bg=T.PAPER,
                       fg=T.shade(color, 0.3), justify="left", anchor="w")
        res.pack(side="right", padx=(8, 12))
        self.rows.append((pose, color, [row, icon, text, l1, l2, res], strip))

    def _toggle_show(self):
        self.cfg["show_guide"] = self.show_var.get()
        self.on_save()

    def tick(self):
        on_cam = self.status.get("camera") == "on"
        pose = self.status.get("pose") if on_cam else None
        if (on_cam, pose) == self.shown:            # repaint only when the shape changes
            return
        self.shown = (on_cam, pose)
        if not on_cam:
            self.live.config(text=T.rtl("Camera is off"), fg=T.MUTED)
        else:
            self.live.config(text=T.rtl("Camera sees:  " + POSE_NAMES.get(pose, "No hand detected")), fg=T.INK)
        for p, color, widgets, strip in self.rows:
            on = p is not None and p == pose
            bg = T.tint(color, 0.88) if on else T.PAPER
            for wdg in widgets:
                wdg.configure(bg=bg)
            strip.configure(bg=color if on else T.PAPER)

    def close(self):
        self.win.destroy()
        self.on_close()
