"""Live hand pointer: a small click-through, always-on-top, per-pixel-alpha window that
follows the hand over every monitor once the system is armed. Purely visual: it never
moves the real Windows pointer and never clicks.

Its own thread (Per-Monitor DPI v2, plain Win32 + UpdateLayeredWindow) so the pointer
redraws the moment the engine has a new position, independent of the Tk loop, and in
true pixels on monitors with different scaling. The same thread shows the 9-point
calibration targets.
"""
import ctypes
import logging
import threading
import time
from ctypes import wintypes

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import screen
from . import theme as T
from .guide import EMOJI_FONT

log = logging.getLogger("gc.overlay")
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = (wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                   wintypes.HINSTANCE, wintypes.LPVOID)
user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
user32.UpdateLayeredWindow.argtypes = (wintypes.HWND, wintypes.HDC, ctypes.c_void_p, ctypes.c_void_p, wintypes.HDC,
                                       ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
user32.SetTimer.argtypes = (wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p)
user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
user32.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
kernel32.GetModuleHandleW.restype = wintypes.HMODULE      # 64-bit handle: the default int would truncate it
kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = (wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, wintypes.HANDLE,
                                   wintypes.DWORD)
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
gdi32.DeleteDC.argtypes = (wintypes.HDC,)

# layered + click-through + topmost + never activates + no taskbar button
EX = 0x00080000 | 0x00000020 | 0x00000008 | 0x08000000 | 0x00000080
WS_POPUP, WM_APP, WM_TIMER, WM_QUIT = 0x80000000, 0x8000, 0x0113, 0x0012
SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
ULW_ALPHA = 2

POSE_ICON = {"open": "✋", "fist": "✊", "thumb_up": "👍", "pen": "🤏", "point": "☝", "victory": "✌", "mouse": "🖱"}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
FADE_S = 0.7          # hand lost: the pointer stays at its last spot and fades out over this


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte), ("SourceConstantAlpha", ctypes.c_ubyte),
                ("AlphaFormat", ctypes.c_ubyte)]


def _rgb(c, a=255):
    return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16), a)


def premultiplied_bgra(img):
    a = np.asarray(img, dtype=np.uint16)
    out = np.empty(a.shape, np.uint8)
    alpha = a[..., 3]
    for i, j in ((0, 2), (1, 1), (2, 0)):
        out[..., i] = a[..., j] * alpha // 255
    out[..., 3] = alpha
    return out


class Layered:
    """One layered window; show(img RGBA, x, y) puts the image's top-left at screen (x, y)."""

    def __init__(self, cls, hinst):
        self.hwnd = user32.CreateWindowExW(EX, cls, "GestureControl pointer", WS_POPUP, 0, 0, 1, 1,
                                           None, None, hinst, None)
        self.visible = False

    def show(self, img, x, y):
        w, h = img.size
        bgra = premultiplied_bgra(img)
        bi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ctypes.c_void_p()
        screen_dc = user32.GetDC(None)
        mem = gdi32.CreateCompatibleDC(screen_dc)
        bmp = gdi32.CreateDIBSection(mem, ctypes.byref(bi), 0, ctypes.byref(bits), None, 0)
        ctypes.memmove(bits, bgra.ctypes.data, w * h * 4)
        old = gdi32.SelectObject(mem, bmp)
        blend = BLENDFUNCTION(0, 0, 255, 1)                 # AC_SRC_OVER, per-pixel alpha
        ok = user32.UpdateLayeredWindow(self.hwnd, screen_dc, ctypes.byref(wintypes.POINT(int(x), int(y))),
                                        ctypes.byref(wintypes.SIZE(w, h)), mem, ctypes.byref(wintypes.POINT(0, 0)),
                                        0, ctypes.byref(blend), ULW_ALPHA)
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(None, screen_dc)
        if ok and not self.visible:
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            self.visible = True
        return bool(ok)

    def hide(self):
        if self.visible:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            self.visible = False


def pointer_image(st, scale, cfg, now):
    """The pointer picture and the dot's position inside it. Pure (tested)."""
    style = cfg.get("style", "skeleton")
    n = max(int(150 * scale), 40)
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = T.STATE.get(st.get("mode", "ready"), T.READY)
    fade = max(0.0, 1.0 - max(0.0, now - st.get("seen", now)) / FADE_S)
    dim = st.get("mode") == "ready"
    alpha = cfg.get("opacity", 0.9) * fade * (0.45 if dim else 1.0)
    if alpha <= 0.01:
        return None, (0, 0)
    a = int(255 * alpha)
    cx = cy = int(n * 0.28)
    r = max(int((7 if dim else 10) * scale), 3)
    if st.get("progress", 0) > 0 and not dim:              # hold gestures: a filling ring round the dot
        rr, w = r + int(8 * scale), max(int(4 * scale), 2)
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=_rgb("#363C4B", a // 2), width=w)
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), -90, -90 + 360 * min(st["progress"], 1.0),
              fill=_rgb(color, a), width=w)
    d.ellipse((cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), fill=(255, 255, 255, a))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_rgb(color, a))
    if dim or style == "dot":
        return img, (cx, cy)
    hx, hy, hs = n * 0.66, n * 0.66, n * 0.28              # where the hand shape goes, and its size
    lm = st.get("lm")
    if style == "skeleton" and lm:
        pts = [(hx + x * hs, hy + y * hs) for x, y in lm]
        w = max(int(3 * scale), 2)                     # readable on a TV 2-3 m away
        for i, j in BONES:
            d.line((pts[i], pts[j]), fill=_rgb(color, a), width=w)
        for p in pts:
            d.ellipse((p[0] - w, p[1] - w, p[0] + w, p[1] + w), fill=(255, 255, 255, a))
    elif style == "icon" and st.get("pose") in POSE_ICON:
        size = max(int(36 * scale), 12)
        try:
            font = ImageFont.truetype(EMOJI_FONT, size)
        except OSError:
            return img, (cx, cy)
        glyph = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text((size, size), POSE_ICON[st["pose"]], font=font, embedded_color=True, anchor="mm")
        if a < 255:
            glyph.putalpha(glyph.getchannel("A").point(lambda v: v * a // 255))
        img.alpha_composite(glyph, (int(hx - size), int(hy - size)))
    return img, (cx, cy)


def target_image(scale, progress, label):
    """A calibration target: a ring, a centre dot and progress as a filling arc."""
    n = int(180 * scale)
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, w, r = n // 2, max(int(6 * scale), 2), int(70 * scale)
    d.ellipse((c - r, c - r, c + r, c + r), fill=(31, 36, 48, 170), outline=(255, 255, 255, 230), width=w)
    if progress > 0:
        d.arc((c - r, c - r, c + r, c + r), -90, -90 + 360 * min(progress, 1.0), fill=_rgb(T.ARMED), width=w * 2)
    d.ellipse((c - 9 * scale, c - 9 * scale, c + 9 * scale, c + 9 * scale), fill=_rgb(T.LASER))
    try:
        d.text((c, c + r * 0.55), label, font=ImageFont.truetype("arial.ttf", int(22 * scale)),
               fill=(255, 255, 255, 255), anchor="mm")
    except OSError:
        pass
    return img


def hand_shape(lm, anchor_xy, size):
    """21 landmarks (frame px) -> points relative to the palm, in hand sizes."""
    ax, ay = anchor_xy
    s = max(size, 1e-6)
    return [((x - ax) / s, (y - ay) / s) for x, y in lm]


class Overlay(threading.Thread):
    """push(state) from the engine; state = {"show", "x", "y" (physical px), "mode", "pose",
    "progress", "lm" (21 points relative to the palm, in hand sizes), "seen" (monotonic t)}."""

    def __init__(self, cfg):
        super().__init__(daemon=True, name="overlay")
        self.cfg = cfg                       # the "overlay" section of the config (live)
        self.state = None
        self.target = None                   # (img, x, y) for calibration, or None
        self.ready = threading.Event()
        self.mons = []
        self.render_ms = 0.0
        self._shown_target = None

    def push(self, state):
        self.state = state
        self._wake()

    def show_target(self, img, x, y):
        self.target = (img, x, y)
        self._wake()

    def hide_target(self):
        self.target = None
        self._wake()

    def refresh_monitors(self, mons):
        self.mons = mons

    def stop(self):
        if self.ready.is_set():
            user32.PostMessageW(self.pointer.hwnd, WM_QUIT, 0, 0)

    def _wake(self):
        if self.ready.is_set():
            user32.PostMessageW(self.pointer.hwnd, WM_APP, 0, 0)

    def run(self):
        screen.pmv2_thread()
        hinst = kernel32.GetModuleHandleW(None)
        self._proc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))   # kept alive on self

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                        ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]
        wc = WNDCLASSW(0, self._proc, 0, 0, hinst, None, None, None, None, "GestureControlPointer")
        user32.RegisterClassW(ctypes.byref(wc))
        self.pointer = Layered("GestureControlPointer", hinst)
        self.tgt = Layered("GestureControlPointer", hinst)
        if not self.mons:
            self.mons = screen.monitors()
        self.ready.set()
        user32.SetTimer(self.pointer.hwnd, 1, 33, None)    # fades and rings animate between engine frames
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message in (WM_APP, WM_TIMER):
                try:
                    self._render()
                except Exception:
                    log.exception("overlay render")
            else:
                user32.DispatchMessageW(ctypes.byref(msg))

    def _render(self):
        t0 = time.perf_counter()
        tg = self.target
        if tg is None:
            self.tgt.hide()
            self._shown_target = None
        elif tg is not self._shown_target:
            self.tgt.show(*tg)
            self._shown_target = tg
        st = self.state
        if not st or not st.get("show") or not self.cfg.get("enabled", True) or (
                st.get("mode") == "ready" and not self.cfg.get("ready_visible", True)):
            self.pointer.hide()
            return
        i = screen.monitor_at(self.mons, st["x"], st["y"]) if self.mons else None
        dpi = self.mons[i]["dpi"] if i is not None else 96
        img, (cx, cy) = pointer_image(st, self.cfg.get("size", 1.0) * dpi / 96, self.cfg, time.monotonic())
        if img is None:
            self.pointer.hide()
            return
        self.pointer.show(img, st["x"] - cx, st["y"] - cy)
        self.render_ms = self.render_ms * 0.95 + (time.perf_counter() - t0) * 1000 * 0.05
