"""Colours and type shared by the overlay, popups and guide.

One colour per situation; the overlay, tray icon and guide sections use the
same one, so "violet" always means mouse mode."""
INK = "#1F2430"       # overlay / popup background, guide headings
PAPER = "#F6F7F9"     # guide background
MUTED = "#5E6577"     # secondary text
OFF = "#8A90A0"
READY = "#4C8DFF"
ARMED = "#2FB37A"
CONFIRM = "#F2A93B"
MOUSE = "#9B6CF6"
LASER = "#E5484D"
SCROLL = "#20B2C8"
ERROR = "#E5484D"

STATE = {"off": OFF, "ready": READY, "armed": ARMED, "confirm": CONFIRM, "mouse": MOUSE,
         "laser": LASER, "scroll": SCROLL, "error": ERROR}

FAMILY = "Segoe UI"


def load_fonts():
    """Kept for call-site compatibility: the English UI uses the system Segoe UI."""


def rtl(s):
    """Text is left-to-right now; kept as an identity hook so call sites need no change."""
    return s


def wrap(text, fnt, width):
    """Break a paragraph into lines ourselves (explicit newlines): Tk's wraplength
    can cut words in the wrong place on Windows."""
    import tkinter.font as tkfont
    f = tkfont.Font(font=fnt)
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if cur and f.measure(cand) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return "\n".join(rtl(line) for line in lines + [cur] if line)


def font(size, bold=False):
    return (FAMILY, size, "bold") if bold else (FAMILY, size)


def _rgb(c):
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def tint(c, k):
    """Mix towards white by k (0..1)."""
    r, g, b = _rgb(c)
    return "#%02x%02x%02x" % tuple(round(v + (255 - v) * k) for v in (r, g, b))


def shade(c, k):
    """Mix towards black by k (0..1)."""
    r, g, b = _rgb(c)
    return "#%02x%02x%02x" % tuple(round(v * (1 - k)) for v in (r, g, b))
