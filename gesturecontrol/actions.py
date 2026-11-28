"""Action dispatcher: SendInput keys/mouse and window maximize/minimize/restore."""
import ctypes
import logging
from ctypes import wintypes

log = logging.getLogger("gc.actions")
user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.WindowFromPoint.argtypes = (wintypes.POINT,)
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
user32.GetAncestor.restype = wintypes.HWND

VK = {"CONTROL": 0x11, "MENU": 0x12, "SHIFT": 0x10, "TAB": 0x09, "HOME": 0x24, "LWIN": 0x5B,
      "A": 0x41, "B": 0x42, "D": 0x44, "L": 0x4C, "W": 0x57, "Y": 0x59, "Z": 0x5A,
      "DELETE": 0x2E, "ESCAPE": 0x1B, "F5": 0x74, "F11": 0x7A,
      "LEFT": 0x25, "RIGHT": 0x27, "PRIOR": 0x21, "NEXT": 0x22}
VK.update({chr(c): c for c in range(0x41, 0x5B)})                 # A-Z
VK.update({str(d): 0x30 + d for d in range(10)})                  # 0-9
VK.update({f"F{n}": 0x6F + n for n in range(1, 13)})              # F1-F12
VK.update({"ALT": 0x12, "CTRL": 0x11, "SPACE": 0x20, "RETURN": 0x0D, "ENTER": 0x0D, "BACK": 0x08, "UP": 0x26,
           "DOWN": 0x28, "END": 0x23, "INSERT": 0x2D, "VOLUME_UP": 0xAF, "VOLUME_DOWN": 0xAE, "VOLUME_MUTE": 0xAD,
           "MEDIA_PLAY_PAUSE": 0xB3, "MEDIA_NEXT": 0xB0, "MEDIA_PREV": 0xB1})
EXTENDED = {"DELETE", "LEFT", "RIGHT", "PRIOR", "NEXT", "HOME", "LWIN", "UP", "DOWN", "END", "INSERT"}

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP = 0x1, 0x2
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x1, 0x2, 0x4
MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL = 0x8000, 0x4000, 0x0800
SW_MAXIMIZE, SW_RESTORE = 3, 9
WM_SYSCOMMAND, SC_MINIMIZE, SC_RESTORE = 0x0112, 0xF020, 0xF120
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


class WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT), ("showCmd", wintypes.UINT),
                ("ptMinPosition", wintypes.POINT), ("ptMaxPosition", wintypes.POINT),
                ("rcNormalPosition", wintypes.RECT)]


def _send(inputs):
    arr = (INPUT * len(inputs))(*inputs)
    if user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)) != len(inputs):
        log.warning("SendInput blocked (err %s) - target may run as admin", ctypes.get_last_error())


def _key(name, up):
    flags = (KEYEVENTF_EXTENDEDKEY if name in EXTENDED else 0) | (KEYEVENTF_KEYUP if up else 0)
    i = INPUT(type=INPUT_KEYBOARD)
    i.u.ki = KEYBDINPUT(VK[name], 0, flags, 0, 0)
    return i


def press(names):
    """Press names together (modifiers first), release in reverse order."""
    _send([_key(n, False) for n in names] + [_key(n, True) for n in reversed(names)])


def _mouse(flags, dx=0, dy=0, data=0):
    i = INPUT(type=INPUT_MOUSE)
    i.u.mi = MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)
    _send([i])


def move_abs(u, v):
    """u, v in 0..1 over the whole virtual desktop; 0..65535 gives sub-pixel steps."""
    _mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
           round(u * 65535), round(v * 65535))


class Dispatcher:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.saved = {}  # hwnd -> WINDOWPLACEMENT before we maximized it
        self.minimized = []  # windows we minimized, newest last (grab + lift brings them back)
        self.grab = None     # (hwnd, dx, dy): a window carried by the fist in mouse mode

    def run(self, actions, hwnd):
        for a in actions:
            if a[:2] not in (("mouse", "move"), ("mouse", "wheel")):
                log.info("action %s%s", a, " (dry-run)" if self.dry_run else "")
            if self.dry_run:
                continue
            if a[0] == "keys":
                press(a[1])
            elif a[0] == "window" and a[1] == "restore_min":
                self.restore_minimized()
            elif a[0] == "window" and hwnd:
                self._window(a[1], hwnd)
            elif a[0] == "at_pointer":
                self._at_pointer(a[1])
            elif a[0] == "mouse":
                if a[1] == "move":
                    move_abs(a[2], a[3])
                    if self.grab:
                        self._follow()
                elif a[1] == "wheel":
                    _mouse(MOUSEEVENTF_WHEEL, data=a[2] * 120)   # + = up, one notch = 120
                else:
                    _mouse(MOUSEEVENTF_LEFTDOWN if a[1] == "down" else MOUSEEVENTF_LEFTUP)

    def _window_at_pointer(self):
        p = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(p))
        hwnd = user32.GetAncestor(user32.WindowFromPoint(p), 2)          # GA_ROOT
        if not hwnd:
            return None, p
        cls = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, cls, 64)
        if cls.value in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return None, p                                                # desktop / taskbar: never
        return hwnd, p

    def _at_pointer(self, what):
        if what == "drop_window":
            self.grab = None
            return
        hwnd, p = self._window_at_pointer()
        if hwnd is None:
            return
        if what == "close_here":
            user32.PostMessageW(hwnd, 0x0010, 0, 0)                       # WM_CLOSE: the app may still ask to save
        elif what == "maximize_here":
            if not user32.IsZoomed(hwnd):
                self._window("toggle", hwnd)
        elif what == "grab_window":
            r = wintypes.RECT()
            if user32.IsZoomed(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
                user32.GetWindowRect(hwnd, ctypes.byref(r))
                # the restored window comes back where it was: put its title bar under the pointer
                user32.SetWindowPos(hwnd, 0, p.x - (r.right - r.left) // 2, p.y - 15, 0, 0, 0x0001 | 0x0004 | 0x0010)
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            self.grab = (hwnd, r.left - p.x, r.top - p.y)
            user32.SetForegroundWindow(hwnd)

    def _follow(self):
        hwnd, dx, dy = self.grab
        if not user32.IsWindow(hwnd):
            self.grab = None
            return
        p = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(p))
        user32.SetWindowPos(hwnd, 0, p.x + dx, p.y + dy, 0, 0, 0x0001 | 0x0004 | 0x0010)  # NOSIZE|NOZORDER|NOACTIVATE

    def restore_minimized(self):
        """Bring back the newest window we minimized that is still minimized."""
        while self.minimized:
            hwnd = self.minimized.pop()
            if user32.IsWindow(hwnd) and user32.IsIconic(hwnd):
                user32.PostMessageW(hwnd, WM_SYSCOMMAND, SC_RESTORE, 0)
                user32.SetForegroundWindow(hwnd)
                return True
        return False

    def _window(self, what, hwnd):
        if what == "minimize":
            if not user32.IsIconic(hwnd):
                self.minimized = [h for h in self.minimized if h != hwnd][-9:] + [hwnd]
                # what the taskbar button does; the standard path for UWP frames (Samsung Notes) too
                user32.PostMessageW(hwnd, WM_SYSCOMMAND, SC_MINIMIZE, 0)
            return
        if user32.IsZoomed(hwnd):
            wp = self.saved.pop(hwnd, None)
            if wp is not None:
                user32.SetWindowPlacement(hwnd, ctypes.byref(wp))
            elif what == "toggle":
                user32.ShowWindow(hwnd, SW_RESTORE)
        elif what == "toggle":
            wp = WINDOWPLACEMENT(length=ctypes.sizeof(WINDOWPLACEMENT))
            if user32.GetWindowPlacement(hwnd, ctypes.byref(wp)):
                self.saved[hwnd] = wp
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
