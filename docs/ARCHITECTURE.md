# System Architecture & Design Document

**Project:** Live Face ID (`live-face-id`)  
**Version:** 0.1.0

---

## 1. Architectural Overview

`live-face-id` separates video acquisition, face detection, person recognition, face anti-spoofing, frame annotation, and user interfaces into independent, testable modules under `src/face_req/`. Both the desktop OpenCV loop and the FastAPI Web UI share the same capture, anti-spoofing, visualization, configuration, and model-management primitives.

```text
                        ┌────────────────────────────────────┐
                        │        CLI Entry (__main__.py)      │
                        │       AppConfig (config.py)        │
                        └─────────┬────────────────┬─────────┘
                                  │                │
                    Desktop Mode  │                │  --web Mode
                                  ▼                ▼
                    ┌──────────────────┐     ┌─────────────────────────┐
                    │   app.py Loop    │     │  LiveRecognitionSession │
                    │ (run_pipeline)   │     │     (web/server.py)     │
                    └────────┬─────────┘     └────────────┬────────────┘
                             │                            │
             ┌───────────────┼───────────────┐            │
             ▼               ▼               ▼            ▼
      ┌────────────┐  ┌─────────────┐  ┌──────────────────────────┐
      │VideoStream │  │FaceDetector │  │     SFaceRecognizer      │
      │(camera.py) │  │ (detectors/)│  │     (recognizer.py)      │
      └────────────┘  └──────┬──────┘  └─────────────┬────────────┘
                             │                       │
                             └───────────┬───────────┘
                                         ▼
                           ┌───────────────────────────┐
                           │    KerasSpoofDetector     │
                           │ (antispoof.py / .h5/.keras)│
                           └─────────────┬─────────────┘
                                         ▼
                           ┌───────────────────────────┐
                           │ Visualizer & Privacy Blur │
                           │      (visualizer.py)      │
                           └─────────────┬─────────────┘
                                         │
                        ┌────────────────┴────────────────┐
                        ▼                                 ▼
              OpenCV GUI / Snapshots            MJPEG Stream + REST JSON
                 (snapshots/)                    (web/static/index.html)
```

---

## 2. Module Responsibilities

### 2.1 Configuration & Entry Point
- [`src/face_req/config.py`](../src/face_req/config.py): Defines the immutable `AppConfig` dataclass, validates bounds (`min_confidence`, `scale`, `match_threshold`, `spoof_threshold`), parses camera index vs. file/URL source strings (`parse_source()`), and builds the CLI parser (`parse_args()`).
- [`src/face_req/__main__.py`](../src/face_req/__main__.py): Lazily imports and routes execution to `run_web_server(config)` when `--web` is set, or `run_pipeline(config)` otherwise.

### 2.2 Video Acquisition & FPS Estimation
- [`src/face_req/camera.py`](../src/face_req/camera.py):
  - `FrameSource` protocol (`read()`, `release()`) enables dependency injection of stub cameras in tests.
  - `VideoStream` opens `cv2.VideoCapture` (preferring `cv2.CAP_DSHOW` for numeric camera indices on Windows). For live cameras/streams (`int` or `rtsp://`/`http://`/`https://`), a daemon `_reader_loop` continuously grabs the newest frame so consumer inference never lags behind buffered frames. For video files, `read()` reads sequentially without dropping frames.
  - `FPSTracker` computes a sliding-window frame rate over the last 30 timestamps (`time.perf_counter()`).

### 2.3 Detection Abstraction & Backends
- [`src/face_req/detectors/base.py`](../src/face_req/detectors/base.py):
  - `Detection` dataclass stores `bbox=(x, y, w, h)`, `confidence`, `keypoints`, and optional `label`, `match_score`, `is_spoof`, and `spoof_score`.
  - `.clamped(frame_width, frame_height)` prevents out-of-bounds ROIs or keypoints.
- [`src/face_req/detectors/__init__.py`](../src/face_req/detectors/__init__.py): Exposes `AVAILABLE_BACKENDS = ("mediapipe", "yunet", "haar")` and lazy `create_detector()` (plus `__getattr__` lazy exports) so importing `face_req` in `--web` mode does not eagerly load MediaPipe.
  - [`mediapipe_detector.py`](../src/face_req/detectors/mediapipe_detector.py): Wraps MediaPipe Tasks `FaceDetector` (`VisionTaskRunningMode.IMAGE`), converting BGR frames to contiguous sRGB `mp.Image` and mapping 6 normalized keypoints to pixel coordinates.
  - [`yunet_detector.py`](../src/face_req/detectors/yunet_detector.py): Wraps `cv2.FaceDetectorYN`, updating `setInputSize((width, height))` whenever frame dimensions change and extracting 5 landmarks.
  - [`haar_detector.py`](../src/face_req/detectors/haar_detector.py): Wraps `cv2.CascadeClassifier` with grayscale conversion and histogram equalization.

### 2.4 Model Registry & Downloader
- [`src/face_req/models.py`](../src/face_req/models.py): Maps `mediapipe`, `yunet`, and `sface` to official model filenames and download URLs in `MODEL_SPECS`. `resolve_model_path()` downloads missing models atomically via a `.tmp` file with a `User-Agent` header and 120s timeout before renaming.

### 2.5 Person Enrollment & Recognition
- [`src/face_req/recognizer.py`](../src/face_req/recognizer.py):
  - `SFaceRecognizer` combines YuNet (`cv2.FaceDetectorYN`) and SFace (`cv2.FaceRecognizerSF`) under a single `threading.Lock` because OpenCV DNN instances mutate shared internal state (`setInputSize`).
  - **Enrollment (`enroll_image`)**:
    1. Resizes oversized uploads (> 1600 px max dimension) while preserving aspect ratio.
    2. Detects faces with YuNet and picks the largest bounding box.
    3. Optionally evaluates the primary face crop with `spoof_detector.predict_face()`; raises `SpoofDetectedError` if flagged as `Spoof` and `block_spoof=True`.
    4. Computes `alignCrop()` and 128-D `feature()` embedding.
    5. Saves `<id>.npy` embedding, `<id>.jpg` padded thumbnail, and updates `gallery.json`.
  - **Recognition (`detect_and_recognize`)**:
    - Compares each detected face's feature against enrolled embeddings using `cv2.FaceRecognizerSF_FR_COSINE`.
    - Assigns `label = person.name` when `best_score >= match_threshold`, or `"Unknown"` otherwise.

### 2.6 Face Anti-Spoofing (`antispoof.py`)
- [`src/face_req/antispoof.py`](../src/face_req/antispoof.py):
  - `SpoofDetector` protocol (`predict_face()`, `annotate_detections()`, `spoof_threshold`) allows injecting test doubles cleanly.
  - `KerasSpoofDetector` (`KerasMobileNetSpoofDetector` alias) reads Keras `.h5` Sequential CNN models (default: `models/model_1_gdrive.h5`, `150×150×3`, `/255.0` scaling) and Keras 3 `.keras` MobileNetV2 archives (`models/best_mobilenet_v2.keras`, `224×224×3`, `[-1, 1]` rescaling) via `pyfive` + `numpy`.
  - At load time, MobileNetV2 `BatchNormalization` layers are folded into preceding `Conv2D`/`DepthwiseConv2D` weights and `1×1` convolutions are reshaped for BLAS `matmul`.
  - **Crop & Scoring**: `_extract_face_crop()` expands each face bounding box by `margin=0.2` clamped to frame bounds. `predict_crop()` computes `spoof_score` and `live_score = 1.0 - spoof_score` (using `invert_labels=True` by default for `1.0 = Live, 0.0 = Spoof`), and classifies `is_spoof = live_score < spoof_threshold` so raising `spoof_threshold` strictly increases anti-spoof strictness.

### 2.7 Visualization & Desktop Loop
- [`src/face_req/visualizer.py`](../src/face_req/visualizer.py): `annotate_frame()` draws color-coded boxes (alert red for `Spoof`, bright cyan-blue for matched `Live`, warm amber for `Live | Unknown`, emerald for plain detection), `Live |` / `Spoof` prefixes, optional Gaussian face blur (`apply_face_blur()`), keypoints, and the top-left HUD (including `SPOOF ALERT` when any face is spoofed, while excluding spoofed faces from `Match:`).
- [`src/face_req/app.py`](../src/face_req/app.py): Implements `detect_with_scale()` (downscales before detection and maps bounding boxes/keypoints back), `save_snapshot()`, and `run_pipeline()` (integrating optional `KerasSpoofDetector`).

### 2.8 Web Server & Single-Page UI
- [`src/face_req/web/server.py`](../src/face_req/web/server.py):
  - `LiveRecognitionSession` owns the background capture/inference thread, latest JPEG buffer, FPS/detection/spoof telemetry, and runtime settings (`blur_faces`, `match_threshold`, `spoof_enabled`, `spoof_threshold`, `invert_spoof_labels`, `block_spoof_uploads`).
  - `create_app()` wires REST endpoints, `/video_feed` MJPEG streaming, and `lifespan` cleanup (`stop_camera()` on shutdown).
- [`src/face_req/web/static/index.html`](../src/face_req/web/static/index.html): Self-contained vanilla HTML/CSS/JS dashboard packaged via `[tool.setuptools.package-data]` in `pyproject.toml`.

---

## 3. Concurrency & Thread Safety

| Component | Threading Model | Synchronization |
| :--- | :--- | :--- |
| `VideoStream` | Daemon `_reader_loop` thread for live cameras | `threading.Lock` protects `_latest_ok` and `_latest_frame` (returns `.copy()`) |
| `LiveRecognitionSession` | Daemon `_capture_loop` thread + Uvicorn worker threads | `threading.Lock` protects camera lifecycle state, `blur_faces`, `spoof_enabled`, `block_spoof_uploads`, `_latest_jpeg`, `_latest_annotated`, and `_latest_detections` |
| `SFaceRecognizer` | Shared across `_capture_loop` and FastAPI upload/delete handlers | `threading.Lock` serializes YuNet `setInputSize`/`detect`, SFace feature extraction, upload spoof check, and gallery file writes |
| `KerasSpoofDetector` | Shared across `_capture_loop` and upload handlers | `threading.Lock` protects `_spoof_threshold`, `_invert_labels`, and forward-pass reads |

---

## 4. Storage Schema (`known_faces/`)

`known_faces/gallery.json` stores an ordered JSON array of registered people:

```json
[
  {
    "id": "a1b2c3d4e5",
    "name": "Alice",
    "created_at": "2026-12-01T05:30:00+00:00",
    "image_filename": "a1b2c3d4e5.jpg",
    "embedding_filename": "a1b2c3d4e5.npy"
  }
]
```

Each entry pairs a cropped face thumbnail (`<id>.jpg`) with a NumPy `float32` 128-D SFace embedding (`<id>.npy`).
