"""Build GestureControl.exe (single file, no console) and copy it to the real Desktop,
with the Android camera app (GestureCam.apk) next to it.

    .venv\\Scripts\\python build.py

The Desktop is resolved with SHGetKnownFolderPath(FOLDERID_Desktop), so a
OneDrive-redirected Desktop is found too. The APK is rebuilt with the cached Gradle
(offline) when there is one, else the last android/build output is used. The exe
carries the APK and adb (platform-tools), so it installs / updates the phone app itself.
"""
import ctypes
import os
import shutil
import subprocess
import sys
import uuid
from ctypes import wintypes
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
FOLDERID_Desktop = uuid.UUID("{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}")


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


def desktop():
    g = GUID.from_buffer_copy(FOLDERID_Desktop.bytes_le)
    out = ctypes.c_wchar_p()
    if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(g), 0, None, ctypes.byref(out)) != 0:
        raise OSError("SHGetKnownFolderPath failed")
    try:
        return Path(out.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)


def icon(path):
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((8, 8, 248, 248), fill="#21b35b")
    d.ellipse((88, 88, 168, 168), fill="white")
    img.save(path, sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])


def build_apk():
    """android/ -> android/GestureCam.apk (debug-signed: adb install accepts it)."""
    android = ROOT / "android"
    gradle = sorted((Path.home() / ".gradle" / "wrapper" / "dists").glob("gradle-*-bin/*/gradle-*/bin/gradle.bat"))
    if gradle:
        subprocess.check_call([str(gradle[-1]), "--offline", "--no-daemon", "-q", "assembleDebug"], cwd=android)
    out = android / "GestureCam.apk"
    shutil.copy2(android / "build" / "outputs" / "apk" / "debug" / "GestureCam-debug.apk", out)
    return out


def adb_dir():
    """platform-tools adb and its two DLLs, packed into the exe."""
    sdk = Path(os.environ.get("ANDROID_HOME") or Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk")
    out = ROOT / "build" / "adb"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("adb.exe", "AdbWinApi.dll", "AdbWinUsbApi.dll"):
        shutil.copy2(sdk / "platform-tools" / f, out / f)
    return out


def main():
    apk = build_apk()
    adb = adb_dir()
    ico = ROOT / "build" / "icon.ico"
    ico.parent.mkdir(exist_ok=True)
    icon(ico)
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--noconsole",
        "--name", "GestureControl", "--icon", str(ico),
        "--add-data", f"{ROOT / 'models' / 'hand_landmarker.task'};models",
        "--add-data", f"{ROOT / 'models' / 'blaze_face_short_range.tflite'};models",
        "--add-data", f"{apk};android",
        "--add-data", f"{adb};adb",
        "--collect-data", "mediapipe", "--collect-binaries", "mediapipe",
        "--hidden-import", "pystray._win32",
        "--exclude-module", "pytest",
        "--exclude-module", "win32com", "--exclude-module", "pythoncom",
        str(ROOT / "main.py"),
    ], cwd=ROOT)
    exe = ROOT / "dist" / "GestureControl.exe"
    target = desktop() / "GestureControl.exe"
    shutil.copy2(exe, target)
    shutil.copy2(apk, desktop() / "GestureCam.apk")
    print(f"built {exe} ({exe.stat().st_size / 1e6:.0f} MB) -> {target}; "
          f"{apk.name} ({apk.stat().st_size / 1e3:.0f} KB) next to it")


if __name__ == "__main__":
    main()
