# Software Requirements Specification (SRS)

**Project:** Live Face ID (`live-face-id`)  
**Version:** 0.1.0  
**License:** MIT ([LICENSE](../LICENSE))

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional, non-functional, interface, and data requirements for `live-face-id` (package `face-req`), a modular Python application for real-time facial detection, photo-based person recognition, and face anti-spoofing.

### 1.2 Scope
The system provides two operating modes over a shared detection, recognition, anti-spoofing, and visualization core:
1. **Browser Web UI (`--web`)**: A FastAPI web server and single-page browser dashboard allowing users to upload reference photos with person names, block or warn on spoofed photo uploads, view a live MJPEG webcam stream, and see registered individuals verified (`Live`) or flagged (`Spoof`) in real time.
2. **Desktop OpenCV Mode**: A CLI-driven desktop window (`cv2.imshow`) supporting real-time face detection across pluggable backends (`mediapipe`, `yunet`, `haar`), anti-spoofing classification (`Live` / `Spoof`), facial keypoint overlays, privacy blur, inference downscaling, and PNG snapshot capture.

### 1.3 Definitions and Acronyms

| Term | Definition |
| :--- | :--- |
| **BGR** | Blue-Green-Red color channel ordering used by OpenCV |
| **CLI** | Command-Line Interface |
| **FPS** | Frames Per Second |
| **HUD** | Heads-Up Display (on-frame status overlay) |
| **MJPEG** | Motion JPEG HTTP streaming format (`multipart/x-mixed-replace`) |
| **PAD** | Presentation Attack Detection (face anti-spoofing) |
| **ROI** | Region of Interest (face bounding box area) |
| **SFace** | Lightweight deep face recognition model (`face_recognition_sface_2021dec.onnx`) |
| **YuNet** | Lightweight CNN face detector (`face_detection_yunet_2023mar.onnx`) |

---

## 2. Overall Description

### 2.1 System Context
`live-face-id` runs locally on the user's workstation without cloud API calls for inference or storage. External network access is used only on first run (if model weights are absent in `models/`) to download official MediaPipe/OpenCV Zoo model files. Anti-spoofing weights (`models/model_1_gdrive.h5` or `models/best_mobilenet_v2.keras`) are loaded directly from disk using `pyfive` + `numpy`, eliminating TensorFlow/h5py runtime dependencies.

### 2.2 User Classes
- **End User (Web UI)**: Enrolls people via photo upload, monitors the live webcam feed for `Live` vs. `Spoof` status, toggles privacy blur or spoof checks, tunes match/spoof thresholds, and saves snapshots through a browser.
- **CLI / Desktop User**: Runs face detection and anti-spoofing from a terminal against a webcam, video file, or RTSP stream with keyboard shortcuts.
- **Developer / Maintainer**: Extends detection or anti-spoofing backends via `FaceDetector` / `SpoofDetector` protocols and verifies behavior with `pytest`.

### 2.3 Operating Environment
- **OS**: Windows, macOS, or Linux (verified on 64-bit Windows with Python `3.15.2`)
- **Runtime**: Python `>= 3.10`
- **Hardware**: CPU execution (XNNPACK delegate for MediaPipe; OpenCV DNN for YuNet/SFace; NumPy vectorized inference for Keras `.h5`/`.keras` anti-spoofing); USB/integrated webcam optional for live capture

---

## 3. Functional Requirements

### 3.1 Video Input & Capture (`FR-1`)
- **FR-1.1**: The system shall accept webcam indices (integers such as `0`), local video file paths, and HTTP/RTSP stream URLs via `--source`.
- **FR-1.2**: `VideoStream` shall use a background reader thread for live cameras/streams to minimize buffer latency and sequential reads for finite video files to avoid dropping frames.
- **FR-1.3**: On Windows, camera index capture shall attempt DirectShow (`cv2.CAP_DSHOW`) first and fall back to OpenCV's default backend if needed.
- **FR-1.4**: Webcam feeds opened by integer index shall support horizontal mirroring (`--no-mirror` to disable).

### 3.2 Multi-Backend Face Detection (`FR-2`)
- **FR-2.1**: All detectors shall implement the `FaceDetector` protocol returning standardized `Detection` objects (`bbox`, `confidence`, `keypoints`, optional `label`, `match_score`, `is_spoof`, and `spoof_score`).
- **FR-2.2**: Bounding boxes and keypoints shall be clamped to frame dimensions via `Detection.clamped()`.
- **FR-2.3**: The system shall support three backends selectable via `--backend` and `create_detector()` with lazy imports so `--web` mode does not fail if desktop backends like `mediapipe` are unused:
  - `mediapipe`: MediaPipe Tasks `FaceDetector` (`blaze_face_short_range.tflite`) with 6 keypoints.
  - `yunet`: OpenCV `FaceDetectorYN` (`face_detection_yunet_2023mar.onnx`) with 5 keypoints.
  - `haar`: OpenCV `CascadeClassifier` (`haarcascade_frontalface_default.xml`) requiring no external downloads.
- **FR-2.4**: The pipeline shall support optional pre-inference downscaling (`--scale` in `[0.1, 1.0]`) and map coordinates back to original frame dimensions.

### 3.3 Person Photo Enrollment (`FR-3`)
- **FR-3.1**: Users shall be able to upload a PNG or JPEG photo alongside a non-empty person name via `POST /api/people`.
- **FR-3.2**: The system shall reject empty names, corrupted/undecodable files, and images containing zero detectable faces with HTTP `400` and a descriptive error message.
- **FR-3.3**: Oversized uploaded images (> 1600 px on the longest side) shall be downscaled proportionally before detection.
- **FR-3.4**: When multiple faces appear in an uploaded photo, `SFaceRecognizer.enroll_image()` shall select the largest face bounding box, optionally run anti-spoofing (`SpoofDetectedError` if blocked), align/crop it with `cv2.FaceRecognizerSF.alignCrop()`, and compute a 128-D embedding via `cv2.FaceRecognizerSF.feature()`.
- **FR-3.5**: Enrolled metadata (`gallery.json`), embeddings (`<id>.npy`), and padded face thumbnails (`<id>.jpg`) shall persist in `known_faces/` (or `--gallery-dir`).
- **FR-3.6**: Users shall be able to list enrolled people (`GET /api/people`), view thumbnails (`GET /api/people/{id}/photo`), and delete records (`DELETE /api/people/{id}`).

### 3.4 Live Person Recognition (`FR-4`)
- **FR-4.1**: During live Web UI streaming, `SFaceRecognizer.detect_and_recognize()` shall compare each detected face's embedding against all enrolled embeddings using cosine similarity (`cv2.FaceRecognizerSF_FR_COSINE`).
- **FR-4.2**: A face whose highest cosine similarity meets or exceeds `match_threshold` (default `0.363`) shall be labeled with the matched person's name and similarity score; otherwise it shall be labeled `"Unknown"`.
- **FR-4.3**: When zero people are enrolled, the recognizer shall still return anonymous face detections (`label=None`).
- **FR-4.4**: Users shall be able to update `match_threshold` (`[0.1, 0.95]` in Web UI; `[0.0, 1.0]` in `AppConfig`) dynamically without restarting the server.

### 3.5 Face Anti-Spoofing (`FR-5`)
- **FR-5.1**: `KerasSpoofDetector` shall support loading Keras `.h5` Sequential CNN models (default: `models/model_1_gdrive.h5`, `150x150x3`) and Keras 3 `.keras` MobileNetV2 archives (`models/best_mobilenet_v2.keras`, `224x224x3`) via `pyfive` + `numpy`.
- **FR-5.2**: For each detected face bounding box, the anti-spoofing detector shall crop the face region with a 20% margin and classify it as **`Spoof`** (`is_spoof=True`) or **`Live`** (`is_spoof=False`).
- **FR-5.3**: Thresholding shall enforce strictness on live confidence: `is_spoof = (live_score < spoof_threshold)`, where `live_score = 1.0 - spoof_score`. Raising `spoof_threshold` (default `0.5`) shall require higher live confidence to pass as `Live` and shall never convert a `Spoof` face into `Live`.
- **FR-5.4**: Label polarity shall be configurable via `--invert-spoof-labels` and the Web UI **Flip Live/Spoof** control (`invert_spoof_labels` in `/api/settings`), with default `invert_labels=True` (`raw_prob` treated as `P(Live)` for `model_1_gdrive.h5`).
- **FR-5.5**: Faces flagged as `Spoof` shall be excluded from verified `matched_names` in Web UI `/api/status` and HUD match indicators.
- **FR-5.6**: When anti-spoofing and `block_spoof_uploads` are enabled, `POST /api/people` shall reject spoofed uploads with HTTP `400` unless `allow_spoof=true` is explicitly submitted.

### 3.6 Visualization & Privacy Controls (`FR-6`)
- **FR-6.1**: `annotate_frame()` shall draw color-coded bounding boxes (alert red for `Spoof`, cyan-blue for matched `Live`, amber for `Live | Unknown`, emerald for plain detection), confidence/recognition/liveness labels (`Live | ...` or `Spoof`), optional keypoints, and a top-left HUD displaying FPS, face count, active backend, verified matches, and `SPOOF ALERT`.
- **FR-6.2**: Privacy blur (`apply_face_blur()`) shall apply Gaussian blur only inside detected face ROIs while leaving the rest of the frame untouched.
- **FR-6.3**: Users shall be able to save timestamped PNG snapshots (`face_YYYYMMDD_HHMMSS_mmm.png`) into `snapshots/` via keyboard `s` (desktop) or `POST /api/snapshot` (Web UI).

### 3.7 Desktop & Web Interfaces (`FR-7`)
- **FR-7.1**: Desktop mode shall support interactive keys: `q`/`Esc` (quit), `s` (snapshot), `b` (toggle blur), and `m` (cycle detector backend).
- **FR-7.2**: Desktop mode shall support `--headless` and `--max-frames` for automated or non-GUI execution, and `--no-spoof`, `--spoof-model-path`, `--spoof-threshold`, `--invert-spoof-labels`, and `--allow-spoof-uploads` for anti-spoofing control.
- **FR-7.3**: Web UI mode (`--web`) shall serve an interactive dashboard at `GET /`, live MJPEG video at `GET /video_feed`, camera start/stop controls, status polling (`GET /api/status`), live settings (`POST /api/settings`), and enrollment management.

---

## 4. External Interface Requirements

### 4.1 Command-Line Interface
Entry points: `python -m face_req` or console script `face-req`.
- Validation rules enforced by `AppConfig`:
  - `min_confidence` in `[0.0, 1.0]`
  - `scale` in `[0.1, 1.0]`
  - `match_threshold` in `[0.0, 1.0]`
  - `spoof_threshold` in `[0.0, 1.0]`

### 4.2 HTTP & Streaming API
Served by FastAPI + Uvicorn (default `http://127.0.0.1:8000`):
- REST JSON endpoints under `/api/*`
- Multipart upload at `POST /api/people` (`name`, `file`, optional `allow_spoof`)
- MJPEG stream at `GET /video_feed` (`multipart/x-mixed-replace; boundary=frame`)

### 4.3 File System Artifacts
- `models/`: Cached `.tflite`/`.onnx` models and local `.h5`/`.keras` anti-spoofing weights
- `known_faces/`: `gallery.json`, `<person_id>.npy`, `<person_id>.jpg`
- `snapshots/`: Annotated `.png` captures

---

## 5. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Performance** | Real-time CPU processing using XNNPACK (MediaPipe), OpenCV DNN (YuNet/SFace), and pre-folded NumPy CNN inference (`~23 ms` per face on `model_1_gdrive.h5`), with `--scale` downscaling for high-resolution cameras. |
| **Concurrency** | Thread-safe camera access and `threading.Lock` synchronization around YuNet `setInputSize()`, SFace matching, `KerasSpoofDetector` settings/inference, and gallery CRUD operations. |
| **Reliability** | Missing or inaccessible cameras shall surface descriptive errors (`camera_error` in Web UI, stderr exit code `1` in CLI) without crashing the server; missing optional anti-spoofing weights log a notice and disable spoof checks gracefully; resources (`VideoStream`, `FaceDetector`) are released in `finally` / `lifespan` hooks. |
| **Privacy** | All face detection, liveness checking, embedding extraction, and gallery storage happen locally on-device with no external telemetry or cloud uploads. |
| **Testability** | Pipeline, visualizer, recognizer, anti-spoofing detector, and FastAPI endpoints shall be testable headlessly via injected `FrameSource`, `FaceDetector`, `SpoofDetector`, and recognizer stubs. |

---

## 6. Requirements Traceability Matrix

| Requirement | Implementation Module(s) | Verification Test(s) |
| :--- | :--- | :--- |
| `FR-1` Video Capture | `src/face_req/camera.py`, `src/face_req/config.py` | `tests/test_app_headless.py`, `tests/test_web_server.py` |
| `FR-2` Multi-Backend Detection | `src/face_req/detectors/*.py`, `src/face_req/app.py` | `tests/test_detectors.py`, `tests/test_app_headless.py` |
| `FR-3` Photo Enrollment | `src/face_req/recognizer.py`, `src/face_req/web/server.py` | `tests/test_recognizer.py`, `tests/test_web_server.py` |
| `FR-4` Live Recognition | `src/face_req/recognizer.py`, `src/face_req/web/server.py` | `tests/test_recognizer.py`, `tests/test_web_server.py` |
| `FR-5` Face Anti-Spoofing | `src/face_req/antispoof.py`, `src/face_req/recognizer.py`, `src/face_req/web/server.py` | `tests/test_antispoof.py`, `tests/test_app_headless.py`, `tests/test_web_server.py` |
| `FR-6` Visualization & Snapshots | `src/face_req/visualizer.py`, `src/face_req/app.py` | `tests/test_visualizer.py`, `tests/test_app_headless.py` |
| `FR-7` Desktop & Web UI | `src/face_req/__main__.py`, `src/face_req/web/*` | `tests/test_web_server.py`, `tests/test_detectors.py` |
