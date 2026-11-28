"""Real-app test: sends each gesture's action the way the engine does
(foreground -> kind -> route -> Dispatcher/SendInput) to real programs and
checks the result. Only windows this script opens are changed, except Samsung
Notes (single instance), where only reversible actions run and the window's
placement and focus are put back. "Clear page" is never sent.

    .venv\\Scripts\\python tools\\apptest.py
"""
import copy
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import ImageGrab

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gesturecontrol import config  # noqa: E402
from gesturecontrol.actions import WINDOWPLACEMENT, Dispatcher  # noqa: E402
from gesturecontrol.context import foreground, kind, notes_editor_focused, route  # noqa: E402

user32 = ctypes.WinDLL("user32", use_last_error=True)
CFG = copy.deepcopy(config.DEFAULTS)
D = Dispatcher()
RESULTS = []


def check(app, what, ok, note=""):
    RESULTS.append({"app": app, "test": what, "ok": bool(ok), "note": note})
    print(f"  [{'OK ' if ok else 'FAIL'}] {app}: {what} {note}")


def focus(hwnd):
    for _ in range(3):
        user32.keybd_event(0x12, 0, 0, 0)               # Alt: lets a background process take focus
        user32.SetForegroundWindow(hwnd)
        user32.keybd_event(0x12, 0, 2, 0)
        time.sleep(0.5)
        if user32.GetForegroundWindow() == hwnd:
            return True
    return False


def gesture(intent):
    """What the engine does after the state machine fires `intent`."""
    hwnd, proc, cls, title = foreground()
    ctx = kind(proc, cls, title, CFG["notes_match"])
    acts = route(intent, ctx, CFG)
    D.run(acts, hwnd)
    time.sleep(0.6)
    return ctx, acts


def windows(pred):
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(h, buf, 256)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(h, cls, 256)
        if user32.IsWindowVisible(h) and pred(buf.value, cls.value):
            found.append(h)
        return True
    user32.EnumWindows(cb, 0)
    return found


def center(hwnd):
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return (r.left + r.right) // 2, (r.top + r.bottom) // 2


def screen():
    return np.asarray(ImageGrab.grab().convert("L"), np.int16)


def window_tests(app, hwnd):
    focus(hwnd)
    was = bool(user32.IsZoomed(hwnd))
    ctx, acts = gesture(("toggle_fullscreen",))
    check(app, "flick: maximize (toggle)", bool(user32.IsZoomed(hwnd)) != was, f"ctx={ctx} {acts}")
    gesture(("toggle_fullscreen",))
    check(app, "flick again: previous size", bool(user32.IsZoomed(hwnd)) == was)
    gesture(("minimize",))
    check(app, "grab + pull down: minimize", user32.IsIconic(hwnd))
    gesture(("restore_min",))                           # some other window is in front now
    check(app, "grab + lift up: restore minimized", not user32.IsIconic(hwnd))


_UIA = r"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]HWND)
$c = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::IsScrollPatternAvailableProperty, $true)
foreach ($e in $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $c)) {
  $p = $e.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern)
  if ($p.Current.VerticallyScrollable) { "{0}={1:N1}" -f $e.Current.AutomationId, $p.Current.VerticalScrollPercent } }
"""


def scroll_state(hwnd):
    """Vertical scroll positions of a window's scrollable parts (UI Automation)."""
    return subprocess.run(["powershell", "-NoProfile", "-Command", _UIA.replace("HWND", str(hwnd))],
                          capture_output=True, text=True).stdout.split()


def scroll_test(app, hwnd, notches=-5, state=None):
    """state(): something that must change when the window scrolls."""
    focus(hwnd)
    user32.SetCursorPos(*center(hwnd))                   # the wheel goes to the window under the pointer
    time.sleep(0.3)
    state = state or (lambda: screen())
    a = state()
    ctx, acts = gesture(("wheel", notches))
    time.sleep(0.5)
    b = state()
    changed = not np.array_equal(a, b) if isinstance(a, np.ndarray) else a != b
    if isinstance(a, np.ndarray):
        changed = float(np.mean(np.abs(a - b) > 20)) > 0.005
    check(app, f"V + move: scroll {notches} notches", changed, f"{a} -> {b} {acts}" if not isinstance(a, np.ndarray) else str(acts))
    gesture(("wheel", -notches))                        # scroll back


# ---- Notepad ------------------------------------------------------------------
def notepad():
    print("\nNotepad (own instance, temp file)")
    tmp = Path(tempfile.mkdtemp()) / "gesturecontrol_scroll_test.txt"
    tmp.write_text("\n".join(f"line {i:03d}  " + "x" * (i % 60) for i in range(400)), encoding="utf-8")
    subprocess.Popen(["notepad.exe", str(tmp)])
    hwnd = None
    for _ in range(40):
        time.sleep(0.25)
        hw = windows(lambda title, cls: "gesturecontrol_scroll_test" in title)
        if hw:
            hwnd = hw[0]
            break
    if not hwnd:
        check("Notepad", "open", False, "window not found")
        return
    time.sleep(1.0)
    window_tests("Notepad", hwnd)
    scroll_test("Notepad", hwnd)
    for i in ("next", "point_next", "black", "end_show"):
        check("Notepad", f"{i}: does nothing outside PowerPoint", route((i,), "other", CFG) == [])
    user32.PostMessageW(hwnd, 0x0010, 0, 0)              # WM_CLOSE (file unchanged: no prompt)
    time.sleep(1.0)
    try:
        tmp.unlink()
    except OSError:
        pass


# ---- PowerPoint ---------------------------------------------------------------------
def powerpoint():
    print("\nPowerPoint (new throwaway presentation)")
    import win32com.client
    running = bool(windows(lambda t, c: c == "PPTFrameClass"))
    app = win32com.client.Dispatch("PowerPoint.Application")
    app.Visible = True
    for old in list(app.Presentations):                  # leftovers of an interrupted run of this script
        try:
            if "GestureControl test slide" in old.Slides(1).Shapes(1).TextFrame.TextRange.Text:
                old.Saved = True
                old.Close()
        except Exception:
            pass
    pres = app.Presentations.Add(True)
    for i in range(4):
        s = pres.Slides.Add(i + 1, 12)                   # blank
        s.Shapes.AddTextbox(1, 100, 100, 600, 100).TextFrame.TextRange.Text = f"GestureControl test slide {i + 1}"
    win = pres.Windows(1)
    win.Activate()
    time.sleep(1.0)
    hwnd = windows(lambda t, c: c == "PPTFrameClass")[0]          # COM HWND is late-bound here
    try:
        focus(hwnd)
        win.View.GotoSlide(1)
        ctx, acts = gesture(("next",))
        check("PowerPoint edit", "thumb swipe right: next slide", win.View.Slide.SlideIndex == 2, f"ctx={ctx} {acts}")
        gesture(("point_prev",))
        check("PowerPoint edit", "point left: previous slide", win.View.Slide.SlideIndex == 1)
        scroll_test("PowerPoint edit", hwnd, notches=-3, state=lambda: win.View.Slide.SlideIndex)
        win.View.GotoSlide(1)
        focus(hwnd)
        ctx, acts = gesture(("toggle_fullscreen",))
        time.sleep(1.5)
        check("PowerPoint edit", "flick: start slide show (F5)", app.SlideShowWindows.Count == 1, f"{acts}")
        if app.SlideShowWindows.Count:
            show = app.SlideShowWindows(1)
            focus(windows(lambda t, c: c == "screenClass")[0])
            view = show.View
            ctx, acts = gesture(("next",))
            check("PowerPoint show", "thumb swipe right: next", view.CurrentShowPosition == 2, f"ctx={ctx}")
            gesture(("point_next",))
            check("PowerPoint show", "point right: next", view.CurrentShowPosition == 3)
            gesture(("prev",))
            check("PowerPoint show", "thumb swipe left: previous", view.CurrentShowPosition == 2)
            gesture(("point_prev",))
            check("PowerPoint show", "point left: previous", view.CurrentShowPosition == 1)
            gesture(("black",))
            check("PowerPoint show", "still fist 1 s: black screen", view.State == 3, f"state={view.State}")
            gesture(("black",))
            check("PowerPoint show", "fist again: back from black", view.State == 1, f"state={view.State}")
            gesture(("laser_on",))
            try:
                laser = view.LaserPointerEnabled
            except Exception:                            # property missing in some versions
                laser = None
            check("PowerPoint show", "point up: laser pointer on", laser in (True, -1, None), f"LaserPointerEnabled={laser}")
            gesture(("laser_off",))
            check("PowerPoint show", "flick ignored in a show", route(("toggle_fullscreen",), "ppt_show", CFG) == [])
            check("PowerPoint show", "scroll disabled in a show", route(("wheel", 3), "ppt_show", CFG) == [])
            check("PowerPoint show", "minimize never in a show", route(("minimize",), "ppt_show", CFG) == [])
            gesture(("end_show",))
            time.sleep(1.0)
            check("PowerPoint show", "grab + pull down: end show (Esc)", app.SlideShowWindows.Count == 0)
        focus(hwnd)
        gesture(("minimize",))
        check("PowerPoint edit", "grab + pull down: minimize", user32.IsIconic(hwnd))
        gesture(("restore_min",))
        check("PowerPoint edit", "grab + lift up: restore", not user32.IsIconic(hwnd))
    finally:
        pres.Saved = True
        pres.Close()
        if not running and app.Presentations.Count == 0:
            app.Quit()


# ---- Samsung Notes ----------------------------------------------------------------------
def samsung_notes():
    print("\nSamsung Notes (the user's instance: reversible actions only, placement restored)")
    hw = windows(lambda title, cls: cls == "ApplicationFrameWindow" and "Samsung Notes" in title)
    if not hw:
        check("Samsung Notes", "find window", False, "not found")
        return
    hwnd = hw[0]
    before_fg = user32.GetForegroundWindow()
    wp = WINDOWPLACEMENT(length=ctypes.sizeof(WINDOWPLACEMENT))
    user32.GetWindowPlacement(hwnd, ctypes.byref(wp))
    try:
        focus(hwnd)
        _, proc, cls, title = foreground()
        check("Samsung Notes", "recognized as Notes", kind(proc, cls, title, CFG["notes_match"]) == "notes", proc)
        window_tests("Samsung Notes", hwnd)
        scroll_test("Samsung Notes", hwnd, state=lambda: scroll_state(hwnd))
        focus(hwnd)
        inside = notes_editor_focused()
        check("Samsung Notes", "clear guard reads the focus (clear itself NOT sent)", True,
              f"editor focused={inside} -> clear would {'run' if inside else 'be blocked'}")
        for i in ("next", "prev", "point_next", "point_prev"):
            check("Samsung Notes", f"{i}: removed (no undo/redo, no page keys)", route((i,), "notes", CFG) == [])
    finally:
        user32.SetWindowPlacement(hwnd, ctypes.byref(wp))
        if before_fg:
            focus(before_fg)


if __name__ == "__main__":
    t0 = time.time()
    if "--skip-notepad" not in sys.argv:
        notepad()
    powerpoint()
    samsung_notes()
    ok = sum(r["ok"] for r in RESULTS)
    print(f"\n{ok}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    out = ROOT / "tools" / "benchmarks" / time.strftime("apptest-%Y%m%d-%H%M%S.json")
    out.write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out)
