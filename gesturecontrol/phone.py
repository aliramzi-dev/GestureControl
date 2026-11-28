"""Android phone/tablet camera over the USB cable.

DeviceWatcher polls `adb devices`; when a device is authorized it installs / updates
our app (GestureCam, android/), starts it and forwards a local TCP port to the app's
abstract socket. PhoneCamera then reads its JPEG frames: no Wi-Fi, no network port on
the phone, and frames only live in memory.
"""
import ctypes
import json
import logging
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("gc.phone")

PKG = "com.gesturecontrol.cam"
APK_VERSION = 3                     # versionCode in android/build.gradle.kts
SOCKET = "gesturecontrol_cam"
PORT = 27183
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

HINTS = {
    "unauthorized": "Confirm the \"Allow USB debugging\" prompt on the phone "
                    "(also tick \"Always allow from this computer\").",
    "offline": "The phone connection is offline: unplug and reconnect the cable, "
               "or turn USB debugging off and on again.",
    "no_debug": "The phone is connected by cable but USB debugging is off: Settings > About phone > "
                "Software information > tap \"Build number\" 7 times; then Developer options > USB debugging.",
}


def _resource(rel):
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / rel


def find_adb():
    """The user's own adb first (an adb server of another version would fight ours), then bundled."""
    cands = [shutil.which("adb")]
    for env in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(env):
            cands.append(str(Path(os.environ[env]) / "platform-tools" / "adb.exe"))
    cands.append(str(Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"))
    found = next((c for c in cands if c and os.path.isfile(c)), None)
    return found or _bundled_adb()


def _bundled_adb():
    """The adb packed in the exe, copied once to %LOCALAPPDATA%: its server keeps running
    after we exit, and a copy inside the one-file temp folder would block its cleanup."""
    src = _resource("adb")
    if not (src / "adb.exe").is_file():
        return None
    dst = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GestureControl" / "adb"
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            t = dst / f.name
            if not t.exists() or t.stat().st_size != f.stat().st_size:
                shutil.copy2(f, t)
    except OSError:
        return str(src / "adb.exe")
    return str(dst / "adb.exe")


def apk_path():
    """The bundled APK (exe), or in a source tree the newest of the copy and the Gradle output."""
    found = [p for p in (_resource("android/GestureCam.apk"),
                         _resource("android/build/outputs/apk/debug/GestureCam-debug.apk")) if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def parse_devices(text):
    """`adb devices -l` -> [(serial, state, {"model": ..., ...})]."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("List of devices", "*")):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        props = dict(p.split(":", 1) for p in parts[2:] if ":" in p)
        out.append((parts[0], parts[1], props))
    return out


def parse_version(dumpsys):
    m = re.search(r"versionCode=(\d+)", dumpsys)
    return int(m.group(1)) if m else None


# ---- "phone plugged in but USB debugging off" ------------------------------------
# A phone in file-transfer mode shows up as a Windows Portable Device on USB even
# without adb. Cheap (cfgmgr32, no PowerShell); vendor IDs of common Android makers.
ANDROID_VIDS = {"04e8", "18d1", "22b8", "2717", "12d1", "2a70", "0bb4", "1004", "0fce", "05c6", "2d95", "22d9",
                "1949", "17ef", "0b05", "19d2", "2ae5"}
_WPD = "{6AC27878-A6FA-4155-BA85-F98F491D4F33}"


def usb_phone_present():
    try:
        cm = ctypes.WinDLL("cfgmgr32")
        guid = (ctypes.c_byte * 16)()
        ctypes.oledll.ole32.CLSIDFromString(_WPD, guid)
        size = ctypes.c_ulong()
        if cm.CM_Get_Device_Interface_List_SizeW(ctypes.byref(size), guid, None, 0) != 0 or size.value < 2:
            return False
        buf = ctypes.create_unicode_buffer(size.value)
        if cm.CM_Get_Device_Interface_ListW(guid, None, buf, size.value, 0) != 0:
            return False
        paths = buf[:size.value].lower()
    except (OSError, AttributeError):
        return False
    return any(f"vid_{v}" in paths for v in ANDROID_VIDS)


class Adb:
    def __init__(self, path):
        self.path = path

    def run(self, *args, serial=None, timeout=15):
        cmd = [self.path] + (["-s", serial] if serial else []) + list(args)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                               errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return r.returncode, (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError) as e:
            return -1, str(e)


class DeviceWatcher(threading.Thread):
    """Every few seconds: which phone is attached and in what state.

    on_change(state, serial, name, hint) is called when it changes; state is one of
    "none" | "no_debug" | "unauthorized" | "offline" | "ready" | "error".
    """

    def __init__(self, on_change, interval=2.5, adb_path=None):
        super().__init__(daemon=True, name="phone-watch")
        self.on_change, self.interval = on_change, interval
        path = adb_path or find_adb()
        self.adb = Adb(path) if path else None
        self.running = True
        self.key = None
        self.prepared = set()          # serials with the app installed and started this session
        self.wake = threading.Event()

    def stop(self):
        self.running = False
        self.wake.set()

    def relaunch(self, serial):
        """The app stopped answering (closed, crashed, phone rebooted): set it up again."""
        self.prepared.discard(serial)
        self.key = None
        self.wake.set()

    def run(self):
        if self.adb is None:
            log.warning("adb not found: phone camera disabled")
            return
        while self.running:
            try:
                self.poll()
            except Exception:
                log.exception("phone watcher")
            self.wake.wait(self.interval)
            self.wake.clear()

    def poll(self):
        code, out = self.adb.run("devices", "-l", timeout=10)
        devs = parse_devices(out) if code == 0 else []
        ready = [d for d in devs if d[1] == "device"]
        if ready:
            serial, _, props = ready[0]
            name = props.get("model", serial).replace("_", " ")
            if serial not in self.prepared:
                err = self.prepare(serial)
                if err:
                    self._emit("error", serial, name, err)
                    return
                self.prepared.add(serial)
            self._emit("ready", serial, name, "")
            return
        self.prepared &= {d[0] for d in devs}
        if devs:
            serial, state, props = devs[0]
            state = state if state in ("unauthorized", "offline") else "offline"
            self._emit(state, serial, props.get("model", serial), HINTS[state])
        elif usb_phone_present():
            self._emit("no_debug", None, "", HINTS["no_debug"])
        else:
            self._emit("none", None, "", "")

    def _emit(self, state, serial, name, hint):
        key = (state, serial)
        if key != self.key:
            self.key = key
            log.info("phone: %s %s %s", state, serial or "", name)
            self.on_change(state, serial, name, hint)

    def prepare(self, serial):
        """Install / update GestureCam, grant the camera, start it, forward the port."""
        a = self.adb
        _, out = a.run("shell", "dumpsys", "package", PKG, serial=serial)
        have = parse_version(out)
        if have is None or have < APK_VERSION:
            apk = apk_path()
            if apk is None:
                return "The Android app file (APK) was not found"
            log.info("installing GestureCam v%d on %s (had %s)", APK_VERSION, serial, have)
            code, out = a.run("install", "-r", str(apk), serial=serial, timeout=120)
            if code != 0 or "Success" not in out:
                log.warning("install failed: %s", out.strip()[-300:])
                return "Installing the app on the phone failed - allow \"Install via USB\" on the phone"
        for perm in ("android.permission.CAMERA", "android.permission.POST_NOTIFICATIONS"):
            a.run("shell", "pm", "grant", PKG, perm, serial=serial)   # fails harmlessly where not allowed
        a.run("shell", "input", "keyevent", "KEYCODE_WAKEUP", serial=serial)
        code, out = a.run("shell", "am", "start", "-n", f"{PKG}/.MainActivity", serial=serial)
        if code != 0 or "Error" in out:
            return "Starting the app on the phone failed"
        code, out = a.run("forward", f"tcp:{PORT}", f"localabstract:{SOCKET}", serial=serial)
        if code != 0:
            return "Could not open the USB port (adb forward)"
        return ""


class ClockSync:
    """Phone clock -> laptop clock from ping/pong pairs: offset = the sample with the
    smallest round trip (NTP-style); good to ~1 ms over USB."""

    def __init__(self, keep=30):
        self.samples, self.keep = [], keep

    def add(self, t_send, t_phone, t_recv):
        self.samples.append((t_recv - t_send, t_phone - (t_send + t_recv) // 2))
        self.samples = self.samples[-self.keep:]

    @property
    def offset(self):
        return min(self.samples)[1] if self.samples else None

    def to_local(self, t_phone):
        off = self.offset
        return None if off is None else t_phone - off


def orient(frame, rot):
    return cv2.rotate(frame, ROTATE[rot]) if rot in ROTATE else frame


class PhoneCamera:
    """Same interface as vision.Camera (open / read / release, .cap, .fails)."""

    def __init__(self, serial, name, cfg):
        self.index = f"phone:{serial}"
        self.serial, self.name = serial, name
        self.cfg = cfg
        self.cap = None                  # the socket while connected (vision.Camera's "is open")
        self.fails = 0
        self.error = ""
        self.hello = {}
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._latest = None              # (jpeg, cap_ns, send_ns, rot, recv_ns)
        self._seq = self._used = 0
        self._alive = False
        self.clock = ClockSync()
        self.stat = {"lat_ms": 0.0, "fps": 0.0, "phone_ms": 0.0, "enc_ms": 0.0, "cam_fps": 0.0}
        self._arrivals = []
        self._lat = []

    # -- connection --------------------------------------------------------------
    def open(self):
        self.release()
        s = None
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=3)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            c = self.cfg
            s.sendall((json.dumps({"w": c.get("phone_width", 1280), "h": c.get("phone_height", 720),
                                   "fps": c.get("phone_fps", 30), "facing": c.get("phone_facing", "front"),
                                   "q": c.get("phone_jpeg_quality", 90), "enc": c.get("phone_encoder", "auto"),
                                   "lock": c.get("phone_lock_camera", True)}) + "\n").encode())
            self._rf = s.makefile("rb", buffering=1 << 16)
            kind, payload = self._read_msg()          # the app answers with hello once the camera opens
            if kind != b"J":
                raise OSError("no hello")
            self.hello = json.loads(payload)
            if "error" in self.hello:
                raise OSError(self.hello["error"])
            s.settimeout(3.0)                          # no frame for 3 s = the phone stopped
        except (OSError, ValueError) as e:
            self.error = str(e) or type(e).__name__
            log.warning("phone camera open failed: %s", self.error)
            if s is not None:
                s.close()
            return False
        self.cap, self.fails, self.error = s, 0, ""
        self._alive = True
        threading.Thread(target=self._reader, daemon=True, name="phone-rx").start()
        threading.Thread(target=self._pinger, daemon=True, name="phone-ping").start()
        log.info("phone camera open: %s", self.hello)
        return True

    def _read_exact(self, n):
        b = self._rf.read(n)
        if b is None or len(b) < n:
            raise OSError("connection closed")
        return b

    def _read_msg(self):
        head = self._read_exact(7)
        if head[:2] != b"GC":
            raise OSError("bad stream")
        n = struct.unpack(">I", head[3:7])[0]
        if n > 20_000_000:
            raise OSError("bad frame size")
        return head[2:3], self._read_exact(n)

    def _reader(self):
        try:
            while self._alive:
                kind, p = self._read_msg()
                now = time.perf_counter_ns()
                if kind == b"F":
                    cap_ns, send_ns, rot, _front = struct.unpack(">qqHB", p[:19])
                    with self._lock:
                        self._latest = (p[19:], cap_ns, send_ns, rot, now)
                        self._seq += 1
                    self._arrivals.append(now)
                    self._new.set()
                elif kind == b"J":
                    m = json.loads(p)
                    if "pong" in m:
                        phone = m["rt"] if self.hello.get("ts") == "realtime" else m["mono"]
                        self.clock.add(m["pong"], phone, now)
                    elif "stat" in m:
                        self.stat["enc_ms"] = m["stat"].get("enc_ms", 0.0)
                        self.stat["cam_fps"] = m["stat"].get("cam_fps", 0.0)
                    elif "error" in m:
                        self.error = m["error"]
                        raise OSError(m["error"])
        except (OSError, ValueError, struct.error) as e:
            if self._alive:
                self.error = self.error or str(e)
                log.warning("phone stream ended: %s", self.error)
        self._alive = False
        self._new.set()

    def _pinger(self):
        while self._alive:
            try:
                self.cap.sendall((json.dumps({"ping": time.perf_counter_ns()}) + "\n").encode())
            except (OSError, AttributeError):
                break
            time.sleep(1.0 if len(self.clock.samples) >= 5 else 0.1)

    def set_lock(self, on):
        try:
            self.cap.sendall((json.dumps({"lock": bool(on)}) + "\n").encode())
        except (OSError, AttributeError):
            pass

    # -- frames --------------------------------------------------------------------
    def read(self, wait=0.5):
        """Newest frame (BGR, upright), decoded only now: frames that arrived while
        the engine was busy are skipped, never queued."""
        if self.cap is None:
            return None
        if self._seq == self._used and self._alive:
            self._new.clear()
            if self._seq == self._used and self._alive and not self._new.wait(wait):
                self.fails += 1
                return None
        if not self._alive:
            self.fails += 100                         # stream ended: make the engine reopen right away
            return None
        with self._lock:
            jpeg, cap_ns, send_ns, rot, recv_ns = self._latest
            self._used = self._seq
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self.fails += 1
            return None
        frame = orient(frame, rot)                    # upright; the profile's own fix is the engine's job
        self.fails = 0
        self._measure(cap_ns, send_ns, recv_ns)
        return frame

    def _measure(self, cap_ns, send_ns, recv_ns):
        """Capture -> ready-to-process without trusting a clock offset: the phone's own
        capture->send time + the laptop's own receive->now time + half the best round trip."""
        now = time.perf_counter_ns()
        rtt = min(self.clock.samples)[0] if self.clock.samples else 0
        self._lat.append((send_ns - cap_ns + now - recv_ns + rtt / 2) / 1e6)
        self._lat = self._lat[-60:]
        cut = now - 2_000_000_000
        self._arrivals = [a for a in self._arrivals if a > cut]
        self.stat.update(lat_ms=float(np.median(self._lat)), fps=len(self._arrivals) / 2.0,
                         phone_ms=(send_ns - cap_ns) / 1e6, laptop_ms=(now - recv_ns) / 1e6, rtt_ms=rtt / 1e6)

    def release(self):
        self._alive = False
        s, self.cap = self.cap, None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


if __name__ == "__main__":       # self-check of the parsers and the clock sync
    t = "List of devices attached\nABCD1234EFGH device product:dm3qxxx model:SM_S918B device:dm3q transport_id:1\n" \
        "emulator-5554 unauthorized\n"
    d = parse_devices(t)
    assert d[0] == ("ABCD1234EFGH", "device", {"product": "dm3qxxx", "model": "SM_S918B", "device": "dm3q",
                                              "transport_id": "1"}) and d[1][1] == "unauthorized"
    assert parse_version("    versionCode=3 minSdk=26 targetSdk=35") == 3 and parse_version("") is None
    c = ClockSync()
    c.add(1000, 5000 + 1010, 1030)     # rtt 30, phone clock = local + 5000
    c.add(2000, 5000 + 2001, 2002)     # rtt 2 wins
    assert c.offset == 5000 and c.to_local(9000) == 4000
    print("ok")
