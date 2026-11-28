"""Window actions with real Win32 calls, on a window this test creates itself
(never a window the user is working in): maximize / back, minimize, bring back."""
import ctypes
import tkinter as tk

import pytest

from gesturecontrol.actions import Dispatcher

user32 = ctypes.WinDLL("user32")


@pytest.fixture(scope="module")
def root():
    r = tk.Tk()                      # one Tk per process: a second Tk() can fail on Store Python
    yield r
    r.destroy()


def pump(root, n=10):
    for _ in range(n):
        root.update()


def window(root, title):
    w = tk.Toplevel(root)
    w.title(title)
    w.geometry("400x300+100+100")
    pump(root)
    return w, user32.GetParent(w.winfo_id()) or w.winfo_id()


def test_maximize_toggle_minimize_and_restore_own_window(root):
    w, hwnd = window(root, "GestureControl window test")
    d = Dispatcher()
    try:
        d.run([("window", "toggle")], hwnd)
        pump(root)
        assert user32.IsZoomed(hwnd)
        d.run([("window", "toggle")], hwnd)                  # repeat = previous size
        pump(root)
        assert not user32.IsZoomed(hwnd)
        assert abs(w.winfo_width() - 400) < 30
        d.run([("window", "minimize")], hwnd)
        pump(root)
        assert user32.IsIconic(hwnd) and d.minimized == [hwnd]
        d.run([("window", "restore_min")], None)              # works whatever is in front now
        pump(root)
        assert not user32.IsIconic(hwnd) and d.minimized == []
        assert d.restore_minimized() is False                 # nothing left to bring back
    finally:
        w.destroy()


def test_dry_run_touches_nothing(root):
    w, hwnd = window(root, "GestureControl dry run test")
    try:
        Dispatcher(dry_run=True).run([("window", "minimize")], hwnd)
        pump(root)
        assert not user32.IsIconic(hwnd)
    finally:
        w.destroy()


def test_maximize_stays_on_the_monitor_of_the_window(root):
    """v3, two monitors: maximize acts on the monitor the window is on, for every
    attached monitor (Per-Monitor-v2 coordinates)."""
    from ctypes import wintypes
    from gesturecontrol import screen
    screen.pmv2_thread()
    mons = screen.monitors()
    for i, mon in enumerate(mons):
        w, hwnd = window(root, f"GestureControl monitor test {i}")
        try:
            l, t, r, b = mon["rect"]
            user32.SetWindowPos(hwnd, 0, l + 50, t + 50, 400, 300, 0x0004)
            pump(root)
            Dispatcher().run([("window", "toggle")], hwnd)
            pump(root)
            rc = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rc))
            assert user32.IsZoomed(hwnd)
            assert screen.monitor_at(mons, (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2) == i
        finally:
            w.destroy()



def test_window_under_the_pointer_is_carried_maximized_and_closed(root):
    """Mouse mode (fist): grab the window under the pointer, carry it, drop it, maximize
    it, close it. Only a window this test creates; the pointer is put back afterwards."""
    from ctypes import wintypes
    from gesturecontrol import screen
    screen.pmv2_thread()
    closed = []
    w, hwnd = window(root, "GestureControl carry test")
    w.protocol("WM_DELETE_WINDOW", lambda: (closed.append(1), w.withdraw()))
    old = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(old))
    d = Dispatcher()
    try:
        user32.SetWindowPos(hwnd, 0, 200, 200, 400, 300, 0x0004)
        user32.SetForegroundWindow(hwnd)
        pump(root)
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        user32.SetCursorPos(r.left + 200, r.top + 150)
        d.run([("at_pointer", "grab_window")], hwnd)
        assert d.grab and d.grab[0] == hwnd
        user32.SetCursorPos(r.left + 320, r.top + 230)            # the fist moved
        d._follow()
        pump(root)
        r2 = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r2))
        assert (r2.left - r.left, r2.top - r.top) == (120, 80)
        d.run([("at_pointer", "drop_window")], hwnd)
        assert d.grab is None
        d.run([("at_pointer", "maximize_here")], hwnd)
        pump(root)
        assert user32.IsZoomed(hwnd)
        d.run([("window", "toggle")], hwnd)
        pump(root)
        d.run([("at_pointer", "close_here")], hwnd)
        pump(root, 20)
        assert closed == [1]
    finally:
        user32.SetCursorPos(old.x, old.y)
        w.destroy()
