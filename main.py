"""GestureControl entry point (also the PyInstaller target)."""
import ctypes
import os
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    try:
        from gesturecontrol.app import main
        sys.exit(main())
    except Exception:
        # the --noconsole build has nowhere to print: leave a trace and tell the user
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GestureControl"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "crash.txt").write_text(traceback.format_exc(), encoding="utf-8")
        ctypes.windll.user32.MessageBoxW(None, f"GestureControl could not start.\n\nDetails: {log_dir / 'crash.txt'}",
                                         "GestureControl", 0x10)
        sys.exit(1)
