# System Architecture & Design Document

**Project:** Live Face ID (`live-face-id`)  
**Version:** 0.1.0

---

## 1. Architectural Overview

`face-req` separates video acquisition, face detection/recognition, frame annotation, and user interfaces into independent, testable modules under `src/face_req/`. Both the desktop OpenCV loop and the FastAPI Web UI share the same capture, visualization, configuration, and model-management primitives.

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
- [`src/face_req/config.py`](../src/face_req/config.py): Defines the immutable `AppConfig` dataclass, validates bounds (`min_confidence`, `scale`, `match_threshold`), parses camera index vs. file/URL source strings (`parse_source()`), and builds the CLI parser (`parse_args()`).
- [`src/face_req/__main__.py`](../src/face_req/__main__.py): Routes execution to `run_web_server(config)` when `--web` is set, or `run_pipeline(config)` otherwise.

### 2.2 Video Acquisition & FPS Estimation
- [`src/face_req/camera.py`](../src/face_req/camera.py):
  - `FrameSource` protocol (`read()`, `release()`) enables dependency injection of stub cameras in tests.
  - `VideoStream` opens `cv2.VideoCapture` (preferring `cv2.CAP_DSHOW` for numeric camera indices on Windows). For live cameras/streams (`int` or `rtsp://`/`http://`/`https://`), a daemon `_reader_loop` continuously grabs the newest frame so consumer inference never lags behind buffered frames. For video files, `read()` reads sequentially without dropping frames.
  - `FPSTracker` computes a sliding-window frame rate over the last 30 timestamps (`time.perf_counter()`).

### 2.3 Detection Abstraction & Backends
- [`src/face_req/detectors/base.py`](../src/face_req/detectors/base.py):
  - `Detection` dataclass stores `bbox=(x, y, w, h)`, `confidence`, `keypoints`, and optional `label` / `match_score`.
  - `.clamped(frame_width, frame_height)` prevents out-of-bounds ROIs or keypoints.
- [`src/face_req/detectors/__init__.py`](../src/face_req/detectors/__init__.py): Exposes `AVAILABLE_BACKENDS = ("mediapipe", "yunet", "haar")` and `create_detector()`.
  - [`mediapipe_detector.py`](../src/face_req/detectors/mediapipe_detector.py): Wraps MediaPipe Tasks `FaceDetector` (`VisionTaskRunningMode.IMAGE`), converting BGR frames to contiguous sRGB `mp.Image` and mapping 6 normalized keypoints to pixel coordinates.
  - [`yunet_detector.py`](../src/face_req/detectors/yunet_detector.py): Wraps `cv2.FaceDetectorYN`, updating `setInputSize((width, height))` whenever frame dimensions change and extracting 5 landmarks.
  - [`haar_detector.py`](../src/face_req/detectors/haar_detector.py): Wraps `cv2.CascadeClassifier` with grayscale conversion and histogram equalization.

### 2.4 Model Registry & Downloader
- [`src/face_req/models.py`](../src/face_req/models.py): Maps `mediapipe`, `yunet`, and `sface` to official model filenames and download URLs in `MODEL_SPECS`. `resolve_model_path()` downloads missing models atomically via a `.tmp` file before renaming.

### 2.5 Person Enrollment & Recognition
- [`src/face_req/recognizer.py`](../src/face_req/recognizer.py):
  - `SFaceRecognizer` combines YuNet (`cv2.FaceDetectorYN`) and SFace (`cv2.FaceRecognizerSF`) under a single `threading.Lock` because OpenCV DNN instances mutate shared internal state (`setInputSize`).
  - **Enrollment (`enroll_image`)**:
    1. Resizes oversized uploads (> 1600 px max dimension) while preserving aspect ratio.
    2. Detects faces with YuNet and picks the largest bounding box.
    3. Computes `alignCrop()` and 128-D `feature()` embedding.
    4. Saves `<id>.npy` embedding, `<id>.jpg` padded thumbnail, and updates `gallery.json`.
  - **Recognition (`detect_and_recognize`)**:
    - Compares each detected face's feature against enrolled embeddings using `cv2.FaceRecognizerSF_FR_COSINE`.
    - Assigns `label = person.name` when `best_score >= match_threshold`, or `"Unknown"` otherwise.

### 2.6 Visualization & Desktop Loop
- [`src/face_req/visualizer.py`](../src/face_req/visualizer.py): `annotate_frame()` draws color-coded boxes (emerald for plain detection, bright cyan-blue for matched people, warm amber for `Unknown`), optional Gaussian face blur (`apply_face_blur()`), keypoints, and the top-left HUD.
- [`src/face_req/app.py`](../src/face_req/app.py): Implements `detect_with_scale()` (downscales before detection and maps bounding boxes/keypoints back), `save_snapshot()`, and `run_pipeline()`.

### 2.7 Web Server & Single-Page UI
- [`src/face_req/web/server.py`](../src/face_req/web/server.py):
  - `LiveRecognitionSession` owns the background capture/inference thread, latest JPEG buffer, FPS/detection telemetry, and runtime settings (`blur_faces`, `match_threshold`).
  - `create_app()` wires REST endpoints, `/video_feed` MJPEG streaming, and `lifespan` cleanup (`stop_camera()` on shutdown).
- [`src/face_req/web/static/index.html`](../src/face_req/web/static/index.html): Self-contained vanilla HTML/CSS/JS dashboard with zero external frontend dependencies.

---

## 3. Concurrency & Thread Safety

| Component | Threading Model | Synchronization |
| :--- | :--- | :--- |
| `VideoStream` | Daemon `_reader_loop` thread for live cameras | `threading.Lock` protects `_latest_ok` and `_latest_frame` (returns `.copy()`) |
| `LiveRecognitionSession` | Daemon `_capture_loop` thread + Uvicorn worker threads | `threading.Lock` protects camera lifecycle state, `blur_faces`, `_latest_jpeg`, `_latest_annotated`, and `_latest_detections` |
| `SFaceRecognizer` | Shared across `_capture_loop` and FastAPI upload/delete handlers | `threading.Lock` serializes YuNet `setInputSize`/`detect`, SFace feature extraction, and gallery file writes |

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
