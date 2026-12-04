# API Reference & User Guide

**Project:** Live Face ID (`live-face-id`)  
**Version:** 0.1.0

---

## Part 1: User Guide

### 1. Web UI Mode (Upload Photo + Live Recognition + Anti-Spoofing)

1. Start the Web UI server:
   ```powershell
   .venv\Scripts\python.exe -m face_req --web
   ```
   *(Without a virtual environment, ensure `python -m pip install -e .` was run first, then run `python -m face_req --web`.)*
2. Open **http://127.0.0.1:8000** in your browser.
3. **Register a Person**:
   - Enter the person's name under **Register Person Photo**.
   - Select a clear, well-lit, front-facing PNG or JPEG image.
   - Leave **Block photo registration if spoof is detected** checked to reject spoofed/screen photos automatically, or uncheck it if you need to register an existing printed/ID portrait.
   - Click **Register Person**. The person appears in the **Registered People** list with a cropped thumbnail.
4. **Live Detection, Recognition & Anti-Spoofing**:
   - The **Live Webcam Stream** starts automatically (or click **Start Camera**).
   - **Live faces**: Highlighted in cyan-blue as `Live | Name (score)` when matched, or warm amber as `Live | Unknown`.
   - **Spoofed faces** (e.g., phone screen or photo held up to the camera): Highlighted in red as `Spoof | Name (score%)` or `Spoof (score%)` with a red `Spoof Detected` header pill and excluded from verified matches.
5. **Live Controls**:
   - **Start Camera / Stop Camera**: Connects or releases the webcam device.
   - **Blur: On / Off**: Toggles Gaussian privacy blur over all detected faces.
   - **Spoof Check: On / Off**: Enables or disables real-time anti-spoofing (`models/model_1_gdrive.h5`).
   - **Flip Live/Spoof**: Inverts model output polarity (`invert_spoof_labels`) if testing an alternative `.h5`/`.keras` model.
   - **Match Sensitivity** (`0.20` – `0.65`, default `0.36`): Adjusts the cosine similarity threshold. Lower values match more loosely; higher values reduce false positives.
   - **Spoof Threshold (Strict)** (`0.10` – `0.90`, default `0.50`): Minimum `live_score` required to pass as `Live`. Increasing this slider makes spoof detection stricter (requiring higher live confidence; otherwise labeling `Spoof`).
   - **Save Snapshot**: Saves the current annotated frame to `snapshots/`.
   - **Remove**: Deletes a registered person and their stored embedding/thumbnail.

### 2. Desktop OpenCV Mode

Run live detection directly in an OpenCV desktop window:

```powershell
# Default MediaPipe backend + anti-spoofing on webcam 0
.venv\Scripts\python.exe -m face_req

# YuNet backend with 0.75x inference scaling and stricter spoof threshold
.venv\Scripts\python.exe -m face_req --backend yunet --scale 0.75 --spoof-threshold 0.65

# Use a custom .keras MobileNetV2 anti-spoof model
.venv\Scripts\python.exe -m face_req --spoof-model-path models/best_mobilenet_v2.keras

# Disable anti-spoofing check for maximum FPS
.venv\Scripts\python.exe -m face_req --no-spoof

# Video file input without horizontal mirroring
.venv\Scripts\python.exe -m face_req --source path\to\video.mp4 --no-mirror

# Offline Haar Cascade with privacy blur enabled
.venv\Scripts\python.exe -m face_req --backend haar --blur
```

Keyboard controls while the OpenCV window is focused:
- **`q`** or **`Esc`**: Quit and release camera
- **`s`**: Save PNG snapshot to `snapshots/`
- **`b`**: Toggle face blur
- **`m`**: Cycle detector (`mediapipe` -> `yunet` -> `haar`)

---

## Part 2: HTTP & Streaming API Reference

Base URL (default): `http://127.0.0.1:8000`

### Health & Dashboard

- **`GET /`**  
  Returns the HTML Web UI (`text/html`).

- **`GET /api/health`**  
  Response (`200 OK`):
  ```json
  {"status": "ok"}
  ```

### Live Status & Camera Control

- **`GET /api/status`**  
  Returns current session telemetry, anti-spoofing state, and settings:
  ```json
  {
    "camera_running": true,
    "camera_error": null,
    "fps": 18.4,
    "faces_count": 1,
    "matched_names": ["Alice"],
    "spoof_detected": false,
    "spoof_count": 0,
    "detections": [
      {
        "bbox": [180, 95, 140, 175],
        "confidence": 0.942,
        "label": "Alice",
        "match_score": 0.614,
        "is_spoof": false,
        "spoof_score": 0.032
      }
    ],
    "blur_faces": false,
    "match_threshold": 0.363,
    "spoof_available": true,
    "spoof_enabled": true,
    "spoof_threshold": 0.5,
    "invert_spoof_labels": true,
    "block_spoof_uploads": true,
    "enrolled_count": 1
  }
  ```

- **`POST /api/camera/start`**  
  Starts the background webcam capture loop and returns the status JSON above. If the camera fails to open, `camera_running` is `false` and `camera_error` contains the reason.

- **`POST /api/camera/stop`**  
  Stops the capture thread, releases the webcam, and returns the updated status JSON.

- **`GET /video_feed`**  
  Streams annotated frames as `multipart/x-mixed-replace; boundary=frame` (MJPEG). When the camera is stopped, streams a status placeholder JPEG.

### Settings & Snapshots

- **`POST /api/settings`**  
  Request body (all fields optional):
  ```json
  {
    "blur_faces": true,
    "match_threshold": 0.42,
    "spoof_enabled": true,
    "spoof_threshold": 0.65,
    "invert_spoof_labels": false,
    "block_spoof_uploads": true
  }
  ```
  - `match_threshold`: `[0.1, 0.95]`
  - `spoof_threshold`: `[0.05, 0.95]`
  Response (`200 OK`): Updated status JSON.

- **`POST /api/snapshot`**  
  Saves the latest annotated live frame as a PNG in `snapshots/`.  
  - `200 OK`: `{"path": "snapshots\\face_20261204_110500_123.png"}`
  - `400 Bad Request`: Returned if no live frame is available (camera stopped).

### Person Enrollment Gallery

- **`GET /api/people`**  
  Response (`200 OK`):
  ```json
  [
    {
      "id": "a1b2c3d4e5",
      "name": "Alice",
      "created_at": "2026-12-01T05:30:00+00:00",
      "thumbnail_url": "/api/people/a1b2c3d4e5/photo"
    }
  ]
  ```

- **`POST /api/people`** (`multipart/form-data`)  
  Form fields:
  - `name` (`string`, required): Display name for the person.
  - `file` (`UploadFile`, required): PNG or JPEG photo containing a face.
  - `allow_spoof` (`bool`, optional, default `false`): When `true`, bypasses upload spoof blocking for that upload.
  - `201 Created`: Returns the created person object.
  - `400 Bad Request`: Empty file, undecodable image, blank name, no face detected, or photo flagged as `Spoof` while `block_spoof_uploads` is enabled.

  Example with `curl`:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/people \
    -F "name=Alice" \
    -F "file=@alice.jpg" \
    -F "allow_spoof=false"
  ```

- **`GET /api/people/{person_id}/photo`**  
  Returns the cropped face thumbnail (`image/jpeg`), or `404 Not Found` if missing.

- **`DELETE /api/people/{person_id}`**  
  Deletes the person's metadata, `.npy` embedding, and `.jpg` thumbnail.  
  - `200 OK`: `{"deleted": true}`
  - `404 Not Found`: Unknown `person_id`.
