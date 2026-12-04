# Live Face ID (`live-face-id`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%7C%20SFace-5C3EE8.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks-00A8E8.svg)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular, real-time **facial detection**, **photo-based person recognition**, and **face anti-spoofing** application in Python powered by **MediaPipe Tasks**, **OpenCV (`YuNet`, `SFace`, `Haar Cascade`)**, **Keras `.h5`/`.keras` (NumPy + `pyfive`)**, and **FastAPI**.

- **Web UI Mode (`--web`)**: Upload a photo of a person, verify liveness against spoofs, and detect & label them in real time on your webcam feed from your browser.
- **Desktop Mode**: Low-latency OpenCV window with switchable detection backends, anti-spoofing (`Live` / `Spoof`), facial keypoints, privacy blur, and snapshot capture.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Web UI (Upload Photo + Live Recognition)](#1-web-ui-upload-photo--live-recognition)
  - [Desktop OpenCV Window](#2-desktop-opencv-window)
- [CLI Options](#cli-options)
- [Web API Reference](#web-api-reference)
- [Documentation](#documentation)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

- **Photo-Based Person Recognition (`yunet+sface`)**
  - Upload a PNG or JPEG photo via the browser UI (`POST /api/people`).
  - Aligns the primary face with **YuNet** (`face_detection_yunet_2023mar.onnx`) and extracts a 128-D embedding with **OpenCV SFace** (`face_recognition_sface_2021dec.onnx`).
  - Stores registered people, thumbnails, and `.npy` embeddings locally in `known_faces/`.
  - Matches live webcam faces by cosine similarity with an adjustable sensitivity slider (`--match-threshold`).
- **Face Anti-Spoofing (`Live` vs `Spoof`)**
  - Evaluates detected faces using [`models/model_1_gdrive.h5`](models/model_1_gdrive.h5) (or `.keras` MobileNetV2 models such as `models/best_mobilenet_v2.keras`) loaded directly in **NumPy + `pyfive`** without requiring TensorFlow or `h5py`.
  - Labels live faces as **`Live`** and presentation attacks (phone screens / printed photos) as **`Spoof`** with a red `SPOOF ALERT` overlay, and excludes spoofed faces from verified matches.
  - Blocks spoofed photo uploads during registration by default (with an optional override checkbox / `--allow-spoof-uploads`).
  - Strict liveness threshold (`--spoof-threshold`): raising the threshold strictly increases anti-spoof strictness (`live_score >= threshold` required for `Live`).
- **Three Pluggable Detection Backends** (`FaceDetector` protocol)
  - `mediapipe` *(desktop default)*: MediaPipe Tasks `FaceDetector` (`blaze_face_short_range.tflite`) with 6 facial keypoints.
  - `yunet`: OpenCV `FaceDetectorYN` lightweight ONNX detector with 5 facial keypoints.
  - `haar`: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) zero-download offline fallback.
- **Real-Time Pipeline & Controls**
  - Threaded capture (`VideoStream`) for live webcams/RTSP streams, and sequential reads for video files.
  - Optional inference downscaling (`--scale`) while rendering overlays at native resolution.
  - Privacy face-blur mode, FPS & match HUD, and timestamped PNG snapshot saving (`snapshots/`).

---

## Architecture

```text
┌───────────────────────────┐        ┌─────────────────────────────────────────┐
│   Webcam / Video Stream   │        │       Desktop Mode + Anti-Spoofing      │
│        (camera.py)        │───────▶│ FaceDetector + KerasSpoofDetector (.h5) │
└───────────────────────────┘        └────────────────────┬────────────────────┘
              │                                           │
              ▼                                           ▼
┌───────────────────────────┐        ┌─────────────────────────────────────────┐
│    Web UI Mode (--web)    │        │            Visualizer & HUD             │
│ SFaceRecognizer + Spoof   │───────▶│   (Live / Spoof labels, visualizer.py)  │
│  Check (YuNet/SFace/H5)   │        └──────────┬───────────────────┬──────────┘
└──────▲──────────────▲─────┘                   │                   │
       │              │                         ▼                   ▼
┌──────┴──────┐ ┌─────┴─────────┐    ┌──────────────────┐ ┌────────────────────┐
│Uploaded Pic │ │ Local Gallery │    │  OpenCV Window   │ │   Browser Web UI   │
│(/api/people)│ │(known_faces/) │    │     (app.py)     │ │(server.py / MJPEG) │
└─────────────┘ └───────────────┘    └──────────────────┘ └────────────────────┘
```

---

## Requirements

- **Python** `3.10+` *(verified on Python `3.15.2`, 64-bit Windows)*
- **Webcam** *(optional for live capture; video files, RTSP streams, and headless tests work without one)*
- Core Python dependencies (defined in [`pyproject.toml`](pyproject.toml)):
  - `mediapipe>=1.0.0`
  - `opencv-contrib-python>=4.8.0`
  - `numpy>=1.26.0`
  - `pyfive==1.2.1`
  - `fastapi>=0.115.0`
  - `uvicorn>=0.30.0`
  - `python-multipart>=0.0.9`

---

## Installation

Clone the repository and install in a virtual environment:

**Windows (PowerShell):**

```powershell
git clone https://github.com/<your-username>/live-face-id.git
cd live-face-id
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux (bash/zsh):**

```bash
git clone https://github.com/<your-username>/live-face-id.git
cd live-face-id
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Alternatively, install dependencies directly with `pip install -r requirements.txt`.)*

> [!NOTE]
> On first run, `mediapipe`, `yunet`, and `sface` automatically download their model weights into `models/`. Use `--backend haar` if you require completely offline operation with zero downloads.

---

## Quick Start

### 1. Web UI (Upload Photo + Live Recognition)

Start the FastAPI web server:

```powershell
python -m face_req --web
```

Open **http://127.0.0.1:8000** in your browser:

1. Under **Register Person Photo**, enter a name, choose a clear front-facing photo (PNG/JPG), and click **Register Person** *(by default, photos flagged as `Spoof` are blocked unless you uncheck "Block photo registration if spoof is detected")*.
2. View the **Live Webcam Stream** — live registered people show **`Live | Name (score)`** in cyan-blue, unrecognized live faces show **`Live | Unknown`**, and spoofed faces show **`Spoof`** in red.
3. Use the UI controls to **Start / Stop Camera**, toggle **Blur**, toggle **Spoof Check**, click **Flip Live/Spoof**, tune **Match Sensitivity** or **Spoof Threshold (Strict)**, **Save Snapshot**, or remove registered people.

Custom host, port, or gallery options:

```powershell
python -m face_req --web --host 0.0.0.0 --port 8080 --match-threshold 0.38 --gallery-dir known_faces
```

### 2. Desktop OpenCV Window

Launch live facial detection using your default webcam (`0`):

```powershell
python -m face_req
```

Or use the installed CLI entry point:

```powershell
face-req --backend yunet --min-confidence 0.6 --scale 0.75
```

Additional examples:

```powershell
# Detect faces in a video file or RTSP stream without horizontal mirroring
python -m face_req --source path/to/video.mp4 --no-mirror

# Start with privacy face-blur enabled using offline Haar Cascade
python -m face_req --backend haar --blur
```

#### Desktop Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `q` or `Esc` | Quit cleanly |
| `s` | Save annotated PNG snapshot to `snapshots/` |
| `b` | Toggle privacy face-blur mode |
| `m` | Cycle detector backend (`mediapipe` -> `yunet` -> `haar`) |

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--source` | `0` | Camera index (e.g. `0`) or path/URL to a video file or RTSP stream |
| `--backend` | `mediapipe` | Desktop detection backend (`mediapipe`, `yunet`, `haar`) |
| `--min-confidence` | `0.5` | Minimum detection confidence in `[0.0, 1.0]` |
| `--scale` | `1.0` | Frame downscale factor in `[0.1, 1.0]` applied before inference |
| `--blur` | `False` | Start with privacy face-blur enabled |
| `--no-keypoints` | `False` | Hide facial keypoints overlay |
| `--no-mirror` | `False` | Disable horizontal mirroring for webcam indices |
| `--snapshots-dir` | `snapshots` | Output directory for saved snapshots |
| `--models-dir` | `models` | Directory for cached model weights |
| `--model-path` | `None` | Explicit path to a `.tflite`, `.task`, `.onnx`, or `.xml` model |
| `--max-frames` | `None` | Exit automatically after processing `N` frames |
| `--headless` | `False` | Run desktop pipeline without opening a GUI window |
| `--web` | `False` | Launch the FastAPI Web UI server |
| `--host` | `127.0.0.1` | Host interface for `--web` mode |
| `--port` | `8000` | Port for `--web` mode |
| `--gallery-dir` | `known_faces` | Directory for registered person photos and embeddings |
| `--match-threshold` | `0.363` | Cosine similarity threshold for recognition in `[0.0, 1.0]` |
| `--no-spoof` | `False` | Disable face anti-spoofing detection |
| `--spoof-model-path` | `models/model_1_gdrive.h5` | Path to Keras `.h5` or `.keras` anti-spoofing model |
| `--spoof-threshold` | `0.5` | Minimum live-confidence threshold in `[0.0, 1.0]` (higher is stricter) |
| `--invert-spoof-labels` | `False` | Flip spoof model output polarity (`raw_prob >= 0.5` as Spoof vs Live) |
| `--allow-spoof-uploads` | `False` | Allow registering uploaded photos even if flagged as `Spoof` |

---

## Web API Reference

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Serves the single-page Web UI dashboard |
| `GET /api/health` | Health check (`{"status": "ok"}`) |
| `GET /api/status` | Live camera state, FPS, face count, matched names, spoof status, and active settings |
| `POST /api/camera/start` | Start live webcam capture |
| `POST /api/camera/stop` | Stop live webcam capture and release camera device |
| `POST /api/settings` | Update `blur_faces`, `match_threshold`, `spoof_enabled`, `spoof_threshold`, `invert_spoof_labels`, or `block_spoof_uploads` |
| `POST /api/snapshot` | Save the current annotated frame to `snapshots/` |
| `GET /api/people` | List all registered people |
| `POST /api/people` | Multipart form upload (`name`, `file`, optional `allow_spoof`) to register a person |
| `GET /api/people/{id}/photo` | Retrieve a registered person's thumbnail JPEG |
| `DELETE /api/people/{id}` | Remove a registered person from the gallery |
| `GET /video_feed` | Live MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) |

---

## Documentation

Detailed project specifications and guides are available in [`docs/`](docs):

- [Software Requirements Specification (`docs/SRS.md`)](docs/SRS.md)
- [System Architecture & Design (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [API Reference & User Guide (`docs/API_AND_USER_GUIDE.md`)](docs/API_AND_USER_GUIDE.md)
- [Testing & Deployment Guide (`docs/TESTING_AND_DEPLOYMENT.md`)](docs/TESTING_AND_DEPLOYMENT.md)

---

## Project Structure

```text
live-face-id/
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── README.md
├── docs/
│   ├── SRS.md                    # Software Requirements Specification
│   ├── ARCHITECTURE.md           # System design, threading & storage schema
│   ├── API_AND_USER_GUIDE.md     # User manual & HTTP/MJPEG API reference
│   └── TESTING_AND_DEPLOYMENT.md # Test suite catalog & deployment checklist
├── models/                       # Detection/recognition (.tflite/.onnx gitignored) & anti-spoof (.h5/.keras)
├── known_faces/                  # Registered person photos & embeddings (gitignored)
├── snapshots/                    # Saved frame captures (gitignored)
├── src/
│   └── face_req/
│       ├── __init__.py
│       ├── __main__.py           # CLI entry point (`python -m face_req`)
│       ├── antispoof.py          # KerasSpoofDetector (.h5 / .keras in NumPy + pyfive)
│       ├── app.py                # Desktop detection loop & snapshot saving
│       ├── camera.py             # VideoStream capture wrapper & FPSTracker
│       ├── config.py             # AppConfig & CLI argument parsing
│       ├── models.py             # Model registry & auto-downloader
│       ├── recognizer.py         # SFaceRecognizer & gallery persistence
│       ├── visualizer.py         # Bounding boxes, Live/Spoof labels, keypoints, blur, HUD
│       ├── detectors/
│       │   ├── __init__.py       # Lazy detector factory (`create_detector`)
│       │   ├── base.py           # Detection dataclass & FaceDetector protocol
│       │   ├── haar_detector.py
│       │   ├── mediapipe_detector.py
│       │   └── yunet_detector.py
│       └── web/
│           ├── __init__.py
│           ├── server.py         # FastAPI app & LiveRecognitionSession
│           └── static/
│               └── index.html    # Browser Web UI
└── tests/
    ├── test_antispoof.py
    ├── test_app_headless.py
    ├── test_detectors.py
    ├── test_recognizer.py
    ├── test_visualizer.py
    └── test_web_server.py
```

---

## Testing

Run the full test suite with `pytest`:

```powershell
pytest -v
```

> [!TIP]
> All unit and Web API tests use synthetic frames and stubbed camera/recognizer fixtures so the full suite runs without requiring a physical webcam.

---

## Troubleshooting

- **`No module named face_req`**: Because the package lives under `src/`, install it into your virtual environment with `pip install -e .` (or `pip install -r requirements.txt`) from the repository root, or run with `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"; python -m face_req --web`).
- **`Unable to open video source: 0`**: Ensure no other app (Zoom, Teams, Camera app, or another `face_req` instance) is holding the webcam, or pass `--source 1` if you have multiple cameras.
- **`No face detected in the uploaded picture`**: Use a well-lit, front-facing photo where the face is clearly visible and unobstructed.
- **False positives / missed matches**: Adjust **Match Sensitivity** in the Web UI (or `--match-threshold` on the CLI). Lower values match more loosely; higher values (`0.40`–`0.50`) require stricter similarity.
- **Anti-spoof polarity or sensitivity**: Raise **Spoof Threshold (Strict)** (`--spoof-threshold`) to require higher live confidence (stricter against spoofs), or click **Flip Live/Spoof** (`--invert-spoof-labels`) if using a custom `.h5`/`.keras` model with inverted output classes. If a static registration photo is blocked as `Spoof`, uncheck *Block photo registration if spoof is detected* in the Web UI.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for the full license text.
