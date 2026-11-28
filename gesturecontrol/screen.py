"""Monitors (Per-Monitor DPI v2 coordinates), hand -> screen mapping and its homography.

Everything here is in physical pixels of the virtual desktop. The Tk UI stays
DPI-unaware as before (it is bitmap-scaled by Windows); the threads that need true
coordinates (engine, overlay) switch themselves to PMv2 with pmv2_thread().
"""
import ctypes
import math
from ctypes import wintypes

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
PMV2 = ctypes.c_void_p(-4)          # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2


def pmv2_thread():
    """Make the calling thread Per-Monitor-v2 aware (Windows 10 1703+); False if unsupported."""
    try:
        user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        return bool(user32.SetThreadDpiAwarenessContext(PMV2))
    except AttributeError:
        return False


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]


_MONENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
                              wintypes.LPARAM)


def monitors():
    """[{"rect": (l, t, r, b), "work": ..., "primary": bool, "dpi": int, "name": str}], primary first.
    Positions come from Windows' own display arrangement (e.g. TV above the laptop)."""
    out = []
    try:
        shcore = ctypes.WinDLL("shcore")
    except OSError:
        shcore = None

    def cb(hmon, _hdc, _rc, _lp):
        mi = MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(mi)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            dx, dy = ctypes.c_uint(96), ctypes.c_uint(96)
            if shcore is not None:
                shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy))   # MDT_EFFECTIVE_DPI
            r, w = mi.rcMonitor, mi.rcWork
            out.append({"rect": (r.left, r.top, r.right, r.bottom), "work": (w.left, w.top, w.right, w.bottom),
                        "primary": bool(mi.dwFlags & 1), "dpi": dx.value, "name": mi.szDevice})
        return True

    user32.EnumDisplayMonitors(None, None, _MONENUM(cb), 0)
    out.sort(key=lambda m: (not m["primary"], m["rect"][1], m["rect"][0]))
    return out


def layout_key(mons):
    return tuple((m["rect"], m["dpi"]) for m in mons)


def layout_json(mons):
    """The layout as stored next to a calibration (JSON has lists, not tuples)."""
    return [[list(m["rect"]), m["dpi"]] for m in mons]


def union(mons):
    return (min(m["rect"][0] for m in mons), min(m["rect"][1] for m in mons),
            max(m["rect"][2] for m in mons), max(m["rect"][3] for m in mons))


def monitor_at(mons, x, y):
    for i, m in enumerate(mons):
        l, t, r, b = m["rect"]
        if l <= x < r and t <= y < b:
            return i
    return None


def clamp_to_monitors(mons, x, y):
    """Points in a gap of the bounding box (uneven layouts) go to the nearest monitor edge."""
    if monitor_at(mons, x, y) is not None:
        return x, y
    best = None
    for m in mons:
        l, t, r, b = m["rect"]
        cx, cy = min(max(x, l), r - 1), min(max(y, t), b - 1)
        d = (cx - x) ** 2 + (cy - y) ** 2
        if best is None or d < best[0]:
            best = (d, cx, cy)
    return best[1], best[2]


def to_input(mons, x, y):
    """Physical pixel -> SendInput absolute (MOUSEEVENTF_VIRTUALDESK) fraction 0..1."""
    l, t, r, b = union(mons)
    return (x - l) / max(r - l - 1, 1), (y - t) / max(b - t - 1, 1)


# ---- homography -------------------------------------------------------------------
def fit_homography(src, dst):
    """Least-squares DLT over all point pairs (no RANSAC: 9 deliberate points, no outliers
    expected). src: camera-normalized (x, y), dst: screen pixels. Returns 3x3 list."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def norm(p):                      # Hartley normalization: a well-conditioned solve
        c = p.mean(0)
        s = math.sqrt(2) / max(np.sqrt(((p - c) ** 2).sum(1)).mean(), 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ts, td = norm(src), norm(dst)
    a = []
    for (x, y), (u, v) in zip(src @ ts[:2, :2].T + ts[:2, 2], dst @ td[:2, :2].T + td[:2, 2]):
        a.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        a.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    h = np.linalg.svd(np.asarray(a))[2][-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return (h / h[2, 2]).tolist()


def fit_affine(src, dst):
    """Least-squares affine map (6 numbers) as a 3x3 matrix. The calibration uses this:
    hand position -> screen is close to affine, and unlike a homography it cannot
    blow up when the points are noisy or bunched together."""
    a = np.column_stack([np.asarray(src, float), np.ones(len(src))])
    m, *_ = np.linalg.lstsq(a, np.asarray(dst, float), rcond=None)
    return [[m[0, 0], m[1, 0], m[2, 0]], [m[0, 1], m[1, 1], m[2, 1]], [0.0, 0.0, 1.0]]


def apply_h(h, x, y):
    p = np.asarray(h) @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def reprojection_px(h, src, dst):
    errs = [math.dist(apply_h(h, *s), d) for s, d in zip(src, dst)]
    return math.sqrt(sum(e * e for e in errs) / len(errs)), max(errs)


def calib_targets(mons, inset=0.1):
    """9 points: a 3x3 grid over the bounding box of all monitors, each moved into the
    monitor it falls on (or the nearest one), kept `inset` away from that monitor's edges."""
    l, t, r, b = union(mons)
    pts = []
    for fy in (0.1, 0.45, 0.9):            # 0.45, not 0.5: stacked screens meet exactly at 0.5
        for fx in (0.1, 0.5, 0.9):
            x, y = clamp_to_monitors(mons, l + fx * (r - l), t + fy * (b - t))
            ml, mt, mr, mb = mons[monitor_at(mons, x, y)]["rect"]
            dx, dy = (mr - ml) * inset, (mb - mt) * inset
            pts.append((round(min(max(x, ml + dx), mr - dx)), round(min(max(y, mt + dy), mb - dy))))
    return pts


class Mapper:
    """Camera-normalized hand position -> physical screen pixel.

    absolute (default): the calibrated homography, or without calibration a fixed
    frame region stretched over all monitors. relative: the old mouse-mode mapping,
    a region centred where the hand was when the mode began. monitor: None = all
    monitors, else the index of the only monitor used.
    """

    def __init__(self, mons, mode="absolute", monitor=None, homography=None, region=(0.15, 0.1, 0.85, 0.9),
                 rel_size=(0.35, 0.35), sensitivity=1.0):
        self.mons, self.mode, self.h = mons, mode, homography
        self.region, self.rel_size, self.sensitivity = region, rel_size, sensitivity
        self.monitor = monitor if monitor is not None and 0 <= monitor < len(mons) else None

    @property
    def target(self):
        return self.mons[self.monitor]["rect"] if self.monitor is not None else union(self.mons)

    def __call__(self, x, y, center=None):
        l, t, r, b = self.target
        if self.mode == "relative":
            cx, cy = center or (0.5, 0.5)
            s = max(self.sensitivity, 0.1)
            px = l + ((x - cx) * s / self.rel_size[0] + 0.5) * (r - l)
            py = t + ((y - cy) * s / self.rel_size[1] + 0.5) * (b - t)
        elif self.h is not None and self.monitor is None:
            px, py = apply_h(self.h, x, y)
        else:
            x0, y0, x1, y1 = self.region
            px = l + (x - x0) / max(x1 - x0, 1e-6) * (r - l)
            py = t + (y - y0) / max(y1 - y0, 1e-6) * (b - t)
        px, py = min(max(px, l), r - 1), min(max(py, t), b - 1)
        if self.monitor is None:
            px, py = clamp_to_monitors(self.mons, px, py)
        return px, py

    def frac(self, x, y, center=None):
        """For the mouse-mode "move" intent: SendInput fraction of the virtual desktop."""
        return to_input(self.mons, *self(x, y, center))


if __name__ == "__main__":
    pmv2_thread()
    for m in monitors():
        print(m)
