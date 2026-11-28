"""Phone camera latency / FPS bench over USB (no frames are kept).

    .venv\Scripts\python tools\phone_bench.py [seconds] [enc=auto|hw|yuv] [WxH] [facing]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gesturecontrol.phone import DeviceWatcher, PhoneCamera  # noqa: E402


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 15
    enc = sys.argv[2] if len(sys.argv) > 2 else "auto"
    w, h = map(int, (sys.argv[3] if len(sys.argv) > 3 else "1280x720").split("x"))
    facing = sys.argv[4] if len(sys.argv) > 4 else "front"
    states = []
    wd = DeviceWatcher(lambda *a: states.append(a))
    wd.poll()
    st = states[-1]
    print("device:", st)
    if st[0] != "ready":
        return
    cam = PhoneCamera(st[1], st[2], {"phone_encoder": enc, "phone_width": w, "phone_height": h,
                                     "phone_facing": facing})
    for _ in range(10):
        if cam.open():
            break
        time.sleep(0.5)
    print("hello:", cam.hello)
    t0, n, decode, lat = time.monotonic(), 0, 0.0, []
    while time.monotonic() - t0 < secs:
        t = time.perf_counter()
        f = cam.read()
        if f is None:
            continue
        decode += time.perf_counter() - t
        n += 1
        if time.monotonic() - t0 > 3:             # after the clock sync and AE lock settle
            lat.append(cam.stat["lat_ms"])
    lat.sort()
    print(f"frames={n} fps_processed={n / secs:.1f} arrival_fps={cam.stat['fps']:.1f} "
          f"cam_fps={cam.stat['cam_fps']:.1f} phone_enc_ms={cam.stat['enc_ms']:.1f} "
          f"phone_ms={cam.stat['phone_ms']:.1f} laptop_ms={cam.stat['laptop_ms']:.1f} rtt_ms={cam.stat['rtt_ms']:.2f} read+decode_ms={decode / max(n, 1) * 1000:.1f} "
          f"latency_ms median={lat[len(lat) // 2] if lat else 0:.0f} p90={lat[int(len(lat) * .9)] if lat else 0:.0f} "
          f"frame={f.shape if f is not None else None}")
    cam.release()


if __name__ == "__main__":
    main()
