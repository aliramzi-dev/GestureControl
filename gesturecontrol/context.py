"""Which app is in front, and what each intent means there (context router)."""
import copy
import ctypes
import json
import logging
import subprocess
from ctypes import wintypes
from pathlib import Path

import psutil

log = logging.getLogger("gc.context")
user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetForegroundWindow.restype = wintypes.HWND
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _pid(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _text(fn, hwnd):
    buf = ctypes.create_unicode_buffer(256)
    fn(hwnd, buf, 256)
    return buf.value


def _proc_name(pid):
    try:
        return psutil.Process(pid).name().lower()
    except (psutil.Error, ValueError):
        return ""


def foreground():
    """(hwnd, process_name, window_class, title) of the foreground window."""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None, "", "", ""
    name = _proc_name(_pid(hwnd))
    if name == "applicationframehost.exe":
        # UWP apps (Samsung Notes) live in a child CoreWindow of another process
        found = []

        def cb(child, _):
            p = _pid(child)
            if p != _pid(hwnd):
                found.append(p)
                return False
            return True

        user32.EnumChildWindows(hwnd, WNDENUMPROC(cb), 0)
        if found:
            name = _proc_name(found[0])
    return hwnd, name, _text(user32.GetClassNameW, hwnd), _text(user32.GetWindowTextW, hwnd)


_FOCUS_PS = r"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$e = [System.Windows.Automation.AutomationElement]::FocusedElement
$w = [System.Windows.Automation.TreeWalker]::ControlViewWalker
for ($i = 0; $e -ne $null -and $i -lt 4; $i++) { $e.Current.AutomationId; $e = $w.GetParent($e) }
"""


def notes_editor_focused():
    """True only when keyboard focus is inside a Samsung Notes note editor.

    In the notes *list* Ctrl+A selects every note and Delete trashes them all,
    so clearing must never run there. The editor's focus element is
    SpenComposerViewScrollViewer (found with UI Automation on this machine).
    Takes ~1 s (PowerShell start), called once per confirmed clear.
    """
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _FOCUS_PS],
                             capture_output=True, text=True, timeout=8,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "Composer" in out


def kind(proc, cls, title, notes_match=("samsungnotes", "samsung notes")):
    if proc == "powerpnt.exe":
        # slide show window / presenter view
        return "ppt_show" if cls in ("screenClass", "PodiumParent") else "ppt_edit"
    hay = (proc + " " + title).lower()
    if any(m in hay for m in notes_match):
        return "notes"
    return "other"


# ---- gesture -> app -> action table (actions.json) ---------------------------------
# Contexts: ppt_show, ppt_edit, notes, other, "*" (any other). Actions:
#   ["keys", "CONTROL", "L"]       keys pressed together
#   ["window", "toggle" | "minimize" | "restore_min"]
#   ["fullscreen"]                 maximize, or F11 when fullscreen_mode = "f11"
#   ["ppt_start_or_fullscreen"]    F5 when ppt_f5_on_fullscreen, else ["fullscreen"]
# [] = the gesture does nothing there. Pointer intents (move / click / wheel) are not here.
DEFAULT_ACTIONS = {
    "toggle_fullscreen": {"ppt_show": [], "ppt_edit": [["ppt_start_or_fullscreen"]], "*": [["fullscreen"]]},
    "minimize": {"ppt_show": [], "*": [["window", "minimize"]]},
    "restore_min": {"ppt_show": [], "*": [["window", "restore_min"]]},
    "end_show": {"ppt_show": [["keys", "ESCAPE"]], "*": []},
    "next": {"ppt_show": [["keys", "RIGHT"]], "ppt_edit": [["keys", "NEXT"]], "*": []},
    "prev": {"ppt_show": [["keys", "LEFT"]], "ppt_edit": [["keys", "PRIOR"]], "*": []},
    "point_next": {"ppt_show": [["keys", "RIGHT"]], "ppt_edit": [["keys", "NEXT"]], "*": []},
    "point_prev": {"ppt_show": [["keys", "LEFT"]], "ppt_edit": [["keys", "PRIOR"]], "*": []},
    "laser_on": {"ppt_show": [["keys", "CONTROL", "L"]], "*": []},
    "laser_off": {"ppt_show": [["keys", "CONTROL", "A"]], "*": []},     # back to the arrow pointer
    "black": {"ppt_show": [["keys", "B"]], "*": []},
    "clear_ok": {"notes": [["keys", "CONTROL", "A"], ["keys", "DELETE"]], "*": []},
}
HELP = ("Gesture > app > action. Apps: ppt_show (slideshow), ppt_edit (PowerPoint editing), notes (Samsung Notes), "
        "other, and * for everything else. Actions: [\"keys\", \"CONTROL\", \"L\"] or [\"window\", \"toggle|minimize|restore_min\"] "
        "or [\"fullscreen\"] or [\"ppt_start_or_fullscreen\"]; [] means do nothing. The file is reloaded automatically after saving.")
ACTIONS = copy.deepcopy(DEFAULT_ACTIONS)
_loaded = (None, None)        # (path, mtime) of the file ACTIONS came from


def _valid(acts):
    from .actions import VK
    for a in acts:
        if not isinstance(a, list) or not a:
            return False
        if a[0] == "keys" and (len(a) < 2 or any(k not in VK for k in a[1:])):
            return False
        if a[0] == "window" and (len(a) != 2 or a[1] not in ("toggle", "minimize", "restore_min")):
            return False
        if a[0] not in ("keys", "window", "fullscreen", "ppt_start_or_fullscreen"):
            return False
    return True


def load_actions(path):
    """Read actions.json over the defaults (writing it the first time); a broken entry is
    skipped with a log line and keeps its default."""
    global ACTIONS, _loaded
    path = Path(path)
    table = copy.deepcopy(DEFAULT_ACTIONS)
    try:
        user = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"_help": HELP, **DEFAULT_ACTIONS}, ensure_ascii=False, indent=2), encoding="utf-8")
        user = {}
    except (OSError, ValueError) as e:
        log.warning("actions.json unreadable (%s): using the defaults", e)
        user = {}
    for name, per_ctx in user.items():
        if name.startswith("_") or not isinstance(per_ctx, dict):
            continue
        for ctx, acts in per_ctx.items():
            if _valid(acts):
                table.setdefault(name, {})[ctx] = acts
            else:
                log.warning("actions.json: bad entry %s / %s ignored: %r", name, ctx, acts)
    ACTIONS = table
    try:
        _loaded = (path, path.stat().st_mtime)
    except OSError:
        _loaded = (path, None)
    return table


def reload_if_changed():
    path, mtime = _loaded
    if path is None:
        return False
    try:
        now = path.stat().st_mtime
    except OSError:
        return False
    if now != mtime:
        load_actions(path)
        log.info("actions.json reloaded")
        return True
    return False


def _expand(a, cfg):
    if a[0] == "fullscreen":
        return [("keys", ["F11"])] if cfg["fullscreen_mode"] == "f11" else [("window", "toggle")]
    if a[0] == "ppt_start_or_fullscreen":
        return [("keys", ["F5"])] if cfg["ppt_f5_on_fullscreen"] else _expand(["fullscreen"], cfg)
    if a[0] == "keys":
        return [("keys", list(a[1:]))]
    return [("window", a[1])]


def route(intent, ctx, cfg, table=None):
    """Map an intent in a context to concrete actions (pure, testable).

    Actions: ("keys", [vk names]) pressed together, ("window", "toggle"|"minimize"|"restore_min"),
    ("mouse", ...). Returns [] when the gesture means nothing here.
    """
    name = intent[0]
    if name == "wheel":
        return [] if ctx == "ppt_show" else [("mouse", "wheel", intent[1])]
    if name == "move":
        return [("mouse", "move", intent[1], intent[2])]
    if name in ("down", "up"):
        return [("mouse", name)]
    if name in ("grab_window", "drop_window", "maximize_here", "close_here"):
        return [("at_pointer", name)]                     # the window under the pointer (mouse mode)
    entry = (ACTIONS if table is None else table).get(name)
    if not entry:
        return []
    acts = entry.get(ctx, entry.get("*", []))
    return [x for a in acts for x in _expand(a, cfg)]
