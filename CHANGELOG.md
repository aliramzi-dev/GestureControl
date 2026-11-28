# Changelog

## 3.0.0
- Phone / tablet camera over a USB cable: the bundled GestureCam Android app streams JPEG frames
  through `adb forward`; no Wi-Fi, no network permission on the phone. The app is installed automatically.
- Multi-monitor and mixed-DPI support, with a live on-screen hand pointer (dot, skeleton or icon).
- 9-point calibration that maps the camera view to all screens (absolute mapping); relative mapping remains.
- Camera orientation wizard (rotation and mirror detected automatically).
- Custom movement templates learned from your own repetitions (`tools/teach.py`).
- Editable gesture, app and action table (`actions.json`), reloaded automatically.
- Optional user lock: only the enrolled person's hands are accepted (clothes-colour signature, numbers only).
- Point left/right to move through slides, grab-and-lift to restore a minimized window, user-selectable hand.
- Full English user interface.

## 2.0.0
- Training wizard and personal model (nearest neighbour or small neural network), with per-gesture
  accuracy, confusion matrices and re-record advice.
- Mouse mode (pen pose), laser pointer, scroll with the V sign, grab-and-pull-down to minimize a window,
  end slideshow with a grab.
- Gesture guide window with live highlighting of the shape the camera sees.
- Tray menu with settings, live-test and dry-run modes, start with Windows, global hotkey.

## 1.0.0
- First release: webcam hand tracking with MediaPipe; maximize window / start slideshow with fist then open,
  next / previous slide by thumbs-up swipe, black screen, clear Samsung Notes page.
