# Testing & Deployment Guide

**Project:** Live Face ID (`live-face-id`)  
**Version:** 0.1.0

---

## 1. Test Strategy

The test suite verifies configuration parsing, detection bounding-box math, frame visualization, recognizer gallery persistence, Keras `.h5`/`.keras` anti-spoofing inference, headless pipeline execution, and FastAPI Web UI endpoints without requiring a physical webcam in automated runs.

| Test Module | Scope | Test Doubles / Environment |
| :--- | :--- | :--- |
| [`tests/test_antispoof.py`](../tests/test_antispoof.py) | `KerasSpoofDetector` missing-file error, `models/model_1_gdrive.h5` & `models/best_mobilenet_v2.keras` inference, `Live`/`Spoof` labels, `invert_labels`, strict `spoof_threshold` escalation, and crop validation | Synthetic NumPy frames; skips model tests only if local model files are absent |
| [`tests/test_detectors.py`](../tests/test_detectors.py) | `Detection.clamped()`, `AppConfig`/`parse_args()`, `create_detector()`, `HaarFaceDetector`, `MediaPipeFaceDetector`, `YuNetFaceDetector`, `resolve_model_path()` | Blank/empty NumPy frames; skips model-backed tests only if local `models/` weights are absent |
| [`tests/test_recognizer.py`](../tests/test_recognizer.py) | `SFaceRecognizer` input validation, blank-frame handling, `match_threshold` bounds, gallery JSON/NPY round-trip & deletion | Temporary `tmp_path` gallery directories |
| [`tests/test_visualizer.py`](../tests/test_visualizer.py) | `apply_face_blur()` ROI isolation, `annotate_frame()` immutability, confidence, recognized/unknown labels, and `Live`/`Spoof` overlays | Synthetic NumPy frames |
| [`tests/test_app_headless.py`](../tests/test_app_headless.py) | `detect_with_scale()` coordinate mapping, `FPSTracker`, `save_snapshot()`, `run_pipeline()` headless execution, cleanup, and anti-spoofing hook | `_StubSource`, `_StubDetector`, and `_FakeSpoof` |
| [`tests/test_web_server.py`](../tests/test_web_server.py) | `/`, `/api/health`, `/api/people` (valid/invalid/no-face/spoof-block/`allow_spoof`/delete), `/api/camera/start`, `/api/camera/stop`, `/api/status`, `/api/snapshot`, `/api/settings` | FastAPI `TestClient` with `_FakeSource`, `_FakeRecognizer`, and `_FakeSpoofDetector` |

---

## 2. Running Automated Tests

Run the full suite from the project root:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Latest verified result: **24 passed** across all 6 test files (`test_antispoof.py`, `test_app_headless.py`, `test_detectors.py`, `test_recognizer.py`, `test_visualizer.py`, `test_web_server.py`).

> [!NOTE]
> On Windows, `starlette.testclient.TestClient` initializes an `asyncio` event loop that creates a loopback TCP `socketpair()`. In restricted environments that block loopback sockets, run `pytest` with loopback access allowed, or run non-Web UI tests with `pytest --ignore=tests/test_web_server.py`.

---

## 3. Manual Verification Checklist

1. **Web UI Live Recognition & Anti-Spoofing**:
   - Run `.venv\Scripts\python.exe -m face_req --web`
   - Open `http://127.0.0.1:8000`
   - Register a clear photo under **Register Person Photo** (verify spoof blocking works when enabled, and `allow_spoof` bypass works when unchecked)
   - Verify live webcam labels a real person as **`Live | <Name>`** and a phone/screen photo as **`Spoof`** (red box + `Spoof Detected` badge)
   - Verify raising **Spoof Threshold (Strict)** toward `0.90` strictly flags borderline faces as `Spoof` (never flipping `Spoof` to `Live`)
   - Verify **Blur**, **Spoof Check**, **Flip Live/Spoof**, **Match Sensitivity**, **Save Snapshot**, **Stop Camera**, and **Remove**
2. **Desktop CLI Mode**:
   - Run `.venv\Scripts\python.exe -m face_req`
   - Verify **`m`** cycles `mediapipe` -> `yunet` -> `haar`
   - Verify **`b`** toggles blur, **`s`** writes a PNG to `snapshots/`, and **`q`** / **`Esc`** exits cleanly

---

## 4. Deployment & Offline Packaging Notes

- **Local Workstation Setup**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install -e .
  ```
- **Running Without a Virtual Environment**:
  ```powershell
  python -m pip install -e .
  python -m face_req --web
  ```
- **Pre-caching Model Weights** (for offline/air-gapped environments):
  Run the downloader once with internet access to populate `models/` (and keep `models/model_1_gdrive.h5` in `models/` for anti-spoofing, loaded via `pyfive==1.2.1` + `numpy` with zero TensorFlow/h5py build steps):
  ```powershell
  .venv\Scripts\python.exe -c "from pathlib import Path; from face_req.models import resolve_model_path; [resolve_model_path(m, Path('models')) for m in ('mediapipe', 'yunet', 'sface')]"
  ```
- **LAN Access (`--web`)**:
  By default, the server binds to `127.0.0.1:8000` (localhost only). To expose on a trusted local network, pass `--host 0.0.0.0 --port 8000`.
