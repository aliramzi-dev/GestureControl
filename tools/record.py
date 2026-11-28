"""Guided gesture recorder for tuning: shows the camera with live diagnostics,
asks for each gesture in turn and saves ONLY landmark numbers (no images) to
tools/recordings/<time>.jsonl.

    .venv\\Scripts\\python tools\\record.py
"""
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
import mediapipe as mp
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gesturecontrol import classifier as C  # noqa: E402
from gesturecontrol.app import resource  # noqa: E402
from gesturecontrol.vision import Camera, HandTracker, MotionGate, RoiPicker  # noqa: E402

STEPS = [  # (label, Persian instruction, seconds)
    ("open_right", "Right hand: open palm facing the camera, hold still", 6),
    ("open_right_far", "The same open palm, but from the usual presenting distance (about 1 to 1.5 m)", 8),
    ("back_right", "Right hand: back of the hand facing the camera", 5),
    ("fist_right", "Right hand: fist, hold still", 6),
    ("flick_right", "Several times in a row: fist, then quick open", 8),
    ("thumb_right", "Thumbs up, hold still", 6),
    ("swipe_right", "Thumbs up and a quick hand move to the right, several times", 8),
    ("swipe_left", "Thumbs up and a quick hand move to the left, several times", 8),
    ("pen_right", "Pen pose: thumb, index and middle fingertips together, ring and little fingers bent", 6),
    ("pen_click", "Pen pose, then open and close the thumb and index fingertips several times (click)", 8),
    ("open_left", "Left hand: open palm facing the camera (to check left/right)", 6),
]


class Recorder:
    def __init__(self):
        out_dir = Path(__file__).resolve().parent / "recordings"
        out_dir.mkdir(exist_ok=True)
        self.out_path = out_dir / time.strftime("%Y%m%d-%H%M%S.jsonl")
        self.out = open(self.out_path, "w", encoding="utf-8")
        self.lock = threading.Lock()
        self.cam = Camera(0, 1280, 720)
        self.tracker = HandTracker(resource("models/hand_landmarker.task"))
        self.gate, self.picker = MotionGate(), RoiPicker()
        self.frame = None
        self.diag = "Opening the camera…"
        self.label = None          # current step label while recording
        self.step = -1
        self.running = True
        self.counts = {}

        self.root = tk.Tk()
        self.root.title("GestureControl - Gesture recording")
        self.root.attributes("-topmost", True)
        self.img = tk.Label(self.root, bg="black")
        self.img.pack()
        self.big = tk.Label(self.root, text="Sit in front of the camera and press \"Start\"",
                            font=("Segoe UI", 18, "bold"), fg="#1864ab")
        self.big.pack(pady=4)
        self.info = tk.Label(self.root, text="", font=("Consolas", 11), justify="left", anchor="w")
        self.info.pack(fill="x", padx=8)
        self.btn = tk.Button(self.root, text="Start", font=("Segoe UI", 13), width=14, command=self.next_step)
        self.btn.pack(pady=6)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.loop, daemon=True).start()
        self.root.after(50, self.tick)

    # ---- sequence ---------------------------------------------------------
    def next_step(self):
        self.step += 1
        if self.step >= len(STEPS):
            self.finish()
            return
        self.btn.config(state="disabled")
        self.countdown(3)

    def countdown(self, n):
        label, text, secs = STEPS[self.step]
        if n > 0:
            self.big.config(text=f"{self.step + 1}/{len(STEPS)}: {text}\nGet ready… {n}", fg="#e67700")
            self.root.after(1000, self.countdown, n - 1)
            return
        self.label = label
        self.big.config(text=f"{self.step + 1}/{len(STEPS)}: {text}\n● Recording", fg="#c92a2a")
        self.root.after(secs * 1000, self.stop_step)

    def stop_step(self):
        self.label = None
        n = self.counts.get(STEPS[self.step][0], 0)
        last = self.step == len(STEPS) - 1
        self.big.config(text=f"Saved ({n} frames with a hand). " + ("Press \"Finish\"" if last else "Press \"Next\""),
                        fg="#2b8a3e")
        self.btn.config(state="normal", text="Finish" if last else "Next")

    def finish(self):
        with self.lock:
            self.out.close()
        self.big.config(text=f"Done. File: {self.out_path.name}\nClose the window", fg="#2b8a3e")
        self.btn.config(state="disabled")

    def close(self):
        self.running = False
        with self.lock:
            if not self.out.closed:
                self.out.close()
        self.root.after(300, self.root.destroy)

    def write(self, rec):
        with self.lock:
            if not self.out.closed:
                self.out.write(json.dumps(rec) + "\n")
                self.out.flush()

    # ---- capture ----------------------------------------------------------
    def loop(self):
        if not self.cam.open():
            self.diag = "Could not open the camera (is GestureControl.exe running? Close it)"
            return
        last = None
        t0 = time.monotonic()
        while self.running:
            f = self.cam.read()
            if f is None:
                continue
            t = time.monotonic()
            f = cv2.flip(f, 1)
            h, w = f.shape[:2]
            moved, mxy = self.gate(f, [0, 0, 1, 1], 0.002)
            roi = self.picker.follow(w, h, *last) if last else self.picker.search(w, h, [0, 0, 1, 1], mxy)
            res = self._detect_all(f, roi, t)
            label = self.label
            lines = []
            for pts, label_raw, score in res:
                hand = C.true_hand(label_raw)
                o = C.observe(pts, hand, w, h)
                s = C.hand_size(pts)
                fr = {n: round(C.dist(pts[0], pts[C.FINGERS[n][2]]) / C.dist(pts[0], pts[C.FINGERS[n][1]]), 2)
                      for n in C.FINGERS}
                lines.append(f"mp_label={label_raw}({score:.2f}) -> hand={hand}  pose={o.pose}  palm={o.palm}  "
                             f"size={s:.0f}px  y={o.y:.2f}  pinch={o.pinch:.2f}")
                lines.append(f"   tip/pip={fr}  thumb45={C.dist(pts[4], pts[5]) / s:.2f}  "
                             f"thumb417={C.dist(pts[4], pts[17]) / s:.2f}")
                for x, y in pts:
                    cv2.circle(f, (int(x), int(y)), 4, (0, 0, 255), -1)
                if label:
                    self.write({"t": round(t - t0, 3), "label": label, "mp_label": label_raw,
                                "score": round(score, 3), "w": w, "h": h,
                                "lm": [[round(x, 1), round(y, 1)] for x, y in pts]})
                    self.counts[label] = self.counts.get(label, 0) + 1
            if res:
                pts0 = res[0][0]
                last = (*C.anchor(pts0), C.hand_size(pts0))
            else:
                last = None
                lines.append("No hand detected")
                if label:
                    self.write({"t": round(t - t0, 3), "label": label, "lm": None})
            cv2.rectangle(f, roi[:2], roi[2:], (0, 200, 255), 2)
            self.diag = "\n".join(lines)
            self.frame = cv2.cvtColor(cv2.resize(f, (800, 450)), cv2.COLOR_BGR2RGB)
            time.sleep(max(0, 1 / 15 - (time.monotonic() - t)))
        self.cam.release()

    def _detect_all(self, frame, roi, t):
        x0, y0, x1, y1 = roi
        crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        tr = self.tracker
        ms = max(int(t * 1000), tr.last_ms + 1)
        tr.last_ms = ms
        r = tr.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), ms)
        cw, ch = x1 - x0, y1 - y0
        return [([(x0 + p.x * cw, y0 + p.y * ch) for p in pts], hd[0].category_name, hd[0].score)
                for pts, hd in zip(r.hand_landmarks, r.handedness)]

    def tick(self):
        if self.frame is not None:
            self._photo = ImageTk.PhotoImage(Image.fromarray(self.frame))
            self.img.config(image=self._photo)
        self.info.config(text=self.diag)
        if self.running:
            self.root.after(60, self.tick)


if __name__ == "__main__":
    Recorder().root.mainloop()
