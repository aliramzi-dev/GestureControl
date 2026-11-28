<p align="center">
  <img src="docs/icon.png" alt="GestureControl icon" width="128">
</p>

<h1 align="center">GestureControl</h1>

<p align="center"><b>Control Windows with hand gestures — offline, from a webcam or your Android phone's camera</b></p>

<p align="center">
  <img alt="Windows 10/11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4?logo=windows&logoColor=white">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-hand%20landmarks-00A67E">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg">
  <img alt="Release" src="https://img.shields.io/github/v/release/aliramzi-dev/GestureControl?include_prereleases">
</p>

<p align="center">
  <img src="docs/screenshots/guide.png" alt="The gesture guide window" width="620">
</p>

## What it is

GestureControl watches your hand through a camera and turns simple gestures into actions on your PC:
advance PowerPoint slides, point a laser, maximize or minimize windows, scroll, clear a Samsung Notes page,
or drive the mouse in the air. Everything runs locally on your machine. It can use the laptop webcam or an
Android phone connected by USB cable (a better camera, placed where you want it).

## Features

**Gestures and default actions** (all editable, see [Configuration](#configuration)). First show an open palm
for half a second to *arm* the system (the indicator turns green); you then have 3 seconds for a gesture, and
every successful gesture extends that window.

| Gesture | PowerPoint slideshow | PowerPoint editing | Samsung Notes / other apps |
|---|---|---|---|
| Fist, then quick open | - | Start slideshow (F5) | Maximize window; repeat = previous size |
| Grab (open palm, fist) and pull down | End slideshow (Esc) | Minimize window | Minimize window |
| Grab and lift up | - | Restore last minimized window | Restore last minimized window |
| Thumbs up, swipe sideways | Next / previous slide | Page down / up | - |
| Point right / left (hold to repeat) | Next / previous slide | Page down / up | - |
| Hold a fist for 1 s | Black screen (repeat to return) | - | - |
| Point up with the index finger | Laser pointer (curl finger to stop) | - | - |
| Fist for 2 s, then thumbs up | - | - | Samsung Notes: clear the page (Ctrl+Z restores) |
| V sign, move hand up / down | - | Scroll | Scroll |
| Pen pose (thumb + index tips together) | Mouse mode: move your hand, pinch to click or drag, open palm to leave | same | same |

- **Live hand pointer overlay:** once armed, a dot (optionally with a hand skeleton or shape icon) follows
  your hand on every screen. It is display only and never clicks.
- **Multi-monitor and mixed-DPI:** the pointer and mouse mode work across all monitors, or a chosen one.
- **9-point calibration:** point at nine circles shown across your screens; an affine mapping is fitted so the
  pointer lands where you point. Relative mapping is available too. Camera rotation and mirror are detected
  automatically during setup.
- **Training wizard and personal model:** record every gesture near and far (landmark numbers only, never
  images). A personal classifier (nearest neighbour or a small neural network) is trained on your hand, with
  per-gesture accuracy, confusion matrices and a one-click re-record for weak gestures.
- **Custom movement templates:** teach your own hand movements with `tools/teach.py` and bind them to actions.
- **User lock (optional):** in a busy room, accept only the enrolled person's hands, recognized by a
  clothes-colour signature next to their face. Only numbers are stored.
- **Phone camera over USB:** the bundled GestureCam Android app streams frames through the USB cable.
- **Tray app:** gesture toggles, left/right hand, live-test and dry-run modes, start with Windows, global hotkey.

## How it works

```mermaid
flowchart LR
    W[Webcam] --> F
    P["Android phone<br/>GestureCam app"] -- "JPEG frames over<br/>adb forward (USB)" --> F[Frame source]
    F --> M["MediaPipe<br/>hand landmarks"]
    M --> C["Classifier<br/>rules + personal model"]
    C --> S["State machine<br/>arm, confirm, motion"]
    S --> X["Context-aware action map<br/>actions.json"]
    X --> I["SendInput / window control /<br/>UI Automation"]
    M --> O[Live pointer overlay]
```

1. **Camera:** a webcam, or the phone. For the phone, `adb` (bundled) installs and starts GestureCam, then
   `adb forward tcp:27183` connects to an abstract local socket inside the app. The app accepts only the
   `adb shell` user and sends JPEG frames; nothing is written to disk.
2. **MediaPipe** (`hand_landmarker.task`) extracts 21 hand landmarks per frame.
3. **Classifier:** generic geometric rules recognize shapes (open, fist, thumbs up, pen, point, V). If you
   trained the wizard, your personal model refines the decision and learns your swipe and scroll directions.
4. **State machine:** arming, hold timers, flicks, swipes, grabs and mouse mode turn shapes and motion into
   *intents* such as `next`, `minimize` or `laser_on`.
5. **Context router:** the foreground window decides the context (PowerPoint slideshow or editing, Samsung
   Notes, other) and `actions.json` maps the intent to keystrokes or window actions, sent with `SendInput`.
   UI Automation checks that keyboard focus is inside an open note before a page is cleared.

## Privacy

GestureControl is fully offline. No frames, landmarks or statistics leave your computer. The GestureCam
Android app declares **no INTERNET permission**, so it cannot send anything over a network; frames travel
only through the USB cable, to a socket that accepts nothing but `adb shell`. Training stores hand-landmark
coordinates and small colour histograms, not images.

## Requirements

- Windows 10 or 11 (64-bit)
- A webcam, **or** an Android 8+ phone/tablet with USB debugging
- About 150 MB of disk space for the portable executable

## Installation

1. Download `GestureControl.exe` from the [Releases](../../releases) page and put it anywhere. It is a single
   portable file; no installer.
2. Run it. The first start opens the training wizard; a tray icon appears.
3. *Optional, phone camera:* on the phone enable **Developer options > USB debugging**, connect the USB
   cable and accept the prompt (tick "Always allow"). GestureControl installs and starts the GestureCam app
   automatically, then switches to the phone camera. `GestureCam.apk` is also attached to each release if you
   prefer to install it by hand.

## Usage

- **First run:** the wizard enrolls you, then asks for each gesture a few times near the camera and a few
  times from farther away (about 0.5-1 m and 2-3 m). Afterwards you see the accuracy of every gesture.
  Retrain any time from the tray menu.
- **Calibration:** for a new camera, run the orientation step and the 9-point calibration (tray >
  Camera > Orientation and 9-point calibration). "Gesture-zone calibration" adjusts the area where gestures
  are accepted and the mouse speed.
- **Turn on / off:** `Ctrl+Alt+G`. If another program owns it, `Ctrl+Alt+Shift+G` is used and a message says
  so. The tray menu always works.
- **Apps it controls:** PowerPoint (slideshow and editing), Samsung Notes, and the foreground window of any
  other program (maximize, minimize, restore, scroll, mouse mode).
- Use **Live test** mode to see what the camera recognizes without sending any keys, and **Dry-run** to log
  actions without executing them.

<p align="center">
  <img src="docs/screenshots/wizard.png" alt="Training wizard" width="420">
  <img src="docs/screenshots/calibration-intro.png" alt="9-point calibration" width="420">
</p>
<p align="center">
  <img src="docs/screenshots/status-pill.png" alt="Status pill and notification" width="420">
  <img src="docs/screenshots/zone-calibration.png" alt="Gesture-zone calibration" width="300">
</p>

*Screenshots are rendered without a live camera; the preview area is a placeholder.*

## Configuration

Settings live in `%APPDATA%\GestureControl\config.json` (tray > Open settings file). The gesture to app to
action table is `%APPDATA%\GestureControl\actions.json`, written on first start and reloaded when saved:

```json
{
  "next":     { "ppt_show": [["keys", "RIGHT"]], "ppt_edit": [["keys", "NEXT"]], "*": [] },
  "minimize": { "ppt_show": [], "*": [["window", "minimize"]] },
  "laser_on": { "ppt_show": [["keys", "CONTROL", "L"]], "*": [] }
}
```

Contexts: `ppt_show`, `ppt_edit`, `notes`, `other` and `*` (everything else). Actions: `["keys", ...]` pressed
together, `["window", "toggle" | "minimize" | "restore_min"]`, `["fullscreen"]`, `["ppt_start_or_fullscreen"]`;
`[]` does nothing. A broken entry is ignored and keeps its default.

## Build from source

Requirements: Python 3.11+, and for the phone app the Android SDK platform-tools plus Gradle 8.9 (offline).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py                 # run from source
.venv\Scripts\python -m pytest -q            # tests
.venv\Scripts\python build.py                # GestureCam.apk, then GestureControl.exe (PyInstaller)
```

`build.py` compiles `android/` with Gradle (offline), bundles the APK and `adb` into a single-file exe and
copies both to your Desktop. The Android app has no AndroidX dependency and no network permission.
`tools/` holds the movement-teaching and recording helpers. The author's personal hand recording used by a few
tests is not included; those tests are skipped automatically.

## Troubleshooting

- **Windows SmartScreen warns about the exe:** the executable is not code-signed. Choose *More info > Run
  anyway*, or build it yourself from source.
- **Camera does not open / is busy:** close other apps using it (Teams, Zoom, the camera app) and other
  copies of GestureControl. It retries automatically.
- **Phone not detected:** accept the USB-debugging prompt on the phone, try another cable or port, and toggle
  USB debugging once. The status pill shows the exact reason.
- **Gestures are missed or wrong:** use even front light, avoid strong backlight, keep your hand about
  0.5-3 m from the camera and fully in frame, and re-run the wizard. The calibration window shows hand size
  in pixels and lighting quality.
- **Pointer moves the wrong way:** change image rotation or mirror in tray > Camera, or redo orientation.
- **Keys do nothing in an elevated (admin) app:** Windows blocks input injection into higher-privilege
  windows; run GestureControl as administrator too.

## License

[MIT](LICENSE) © 2026 Ali Ramzi. Hand tracking uses [MediaPipe](https://github.com/google-ai-edge/mediapipe)
and its pre-trained models, licensed under Apache-2.0.
