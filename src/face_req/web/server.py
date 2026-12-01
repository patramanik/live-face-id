"""FastAPI web server for person enrollment and live webcam recognition."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel, Field

from face_req.app import save_snapshot
from face_req.camera import FPSTracker, FrameSource, VideoStream
from face_req.config import AppConfig
from face_req.detectors.base import Detection
from face_req.recognizer import DEFAULT_MATCH_THRESHOLD, SFaceRecognizer
from face_req.visualizer import annotate_frame


_STATIC_DIR = Path(__file__).resolve().parent / "static"


class SettingsUpdate(BaseModel):
    """Payload for updating live recognition settings."""

    blur_faces: bool | None = None
    match_threshold: float | None = Field(default=None, ge=0.1, le=0.95)


def _render_placeholder_jpeg(message: str) -> bytes:
    canvas = np.zeros((420, 640, 3), dtype=np.uint8)
    canvas[:] = (22, 26, 34)
    cv2.putText(
        canvas,
        message,
        (48, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (220, 226, 235),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else b""


class LiveRecognitionSession:
    """Thread-safe controller managing webcam capture, recognition, and MJPEG frames."""

    def __init__(
        self,
        config: AppConfig,
        *,
        recognizer: SFaceRecognizer | None = None,
        source_factory: Callable[[AppConfig], FrameSource] | None = None,
    ) -> None:
        self.config = config
        self.recognizer = recognizer or SFaceRecognizer(
            models_dir=config.models_dir,
            gallery_dir=config.gallery_dir,
            min_confidence=max(0.5, config.min_confidence),
            match_threshold=config.match_threshold,
        )
        self._source_factory = source_factory or (lambda cfg: VideoStream(cfg.source))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: FrameSource | None = None

        self.blur_faces = config.blur_faces
        self._camera_running = False
        self._camera_error: str | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_annotated: np.ndarray | None = None
        self._latest_fps: float = 0.0
        self._latest_detections: list[Detection] = []

    def start_camera(self) -> dict[str, Any]:
        with self._lock:
            if self._camera_running and self._thread is not None and self._thread.is_alive():
                return self.get_status_locked()

            self._camera_error = None
            try:
                stream = self._source_factory(self.config)
            except Exception as exc:
                self._camera_running = False
                self._camera_error = str(exc)
                return self.get_status_locked()

            self._stream = stream
            self._stop_event.clear()
            self._camera_running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return self.get_status_locked()

    def stop_camera(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
            stream = self._stream
            self._thread = None
            self._stream = None
            self._camera_running = False
            self._latest_fps = 0.0
            self._latest_detections = []

        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        if stream is not None:
            stream.release()
        return self.get_status()

    def _capture_loop(self) -> None:
        fps_tracker = FPSTracker()
        while not self._stop_event.is_set():
            with self._lock:
                stream = self._stream
                blur_faces = self.blur_faces
            if stream is None:
                break

            ok, frame = stream.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            if self.config.mirror and isinstance(self.config.source, int):
                frame = cv2.flip(frame, 1)

            detections = self.recognizer.detect_and_recognize(frame)
            fps = fps_tracker.tick()
            annotated = annotate_frame(
                frame,
                detections,
                fps=fps,
                backend_name=self.recognizer.name,
                blur_faces=blur_faces,
                show_keypoints=self.config.show_keypoints,
            )
            encoded_ok, buffer = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82]
            )
            jpeg_bytes = buffer.tobytes() if encoded_ok else None

            with self._lock:
                self._latest_fps = fps
                self._latest_detections = detections
                self._latest_annotated = annotated
                if jpeg_bytes is not None:
                    self._latest_jpeg = jpeg_bytes

    def update_settings(
        self,
        *,
        blur_faces: bool | None = None,
        match_threshold: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if blur_faces is not None:
                self.blur_faces = blur_faces
            if match_threshold is not None:
                self.recognizer.match_threshold = match_threshold
            return self.get_status_locked()

    def capture_snapshot(self) -> Path:
        with self._lock:
            frame = self._latest_annotated.copy() if self._latest_annotated is not None else None
        if frame is None:
            raise RuntimeError("No live frame available to snapshot. Start the camera first.")
        return save_snapshot(frame, self.config.snapshots_dir)

    def get_status_locked(self) -> dict[str, Any]:
        matched_names = sorted(
            {
                det.label
                for det in self._latest_detections
                if det.label is not None and det.label != "Unknown"
            }
        )
        detections_payload = [
            {
                "bbox": list(det.bbox),
                "confidence": round(det.confidence, 3),
                "label": det.label,
                "match_score": round(det.match_score, 3) if det.match_score is not None else None,
            }
            for det in self._latest_detections
        ]
        return {
            "camera_running": self._camera_running,
            "camera_error": self._camera_error,
            "fps": round(self._latest_fps, 1),
            "faces_count": len(self._latest_detections),
            "matched_names": matched_names,
            "detections": detections_payload,
            "blur_faces": self.blur_faces,
            "match_threshold": round(self.recognizer.match_threshold, 3),
            "enrolled_count": len(self.recognizer.list_people()),
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self.get_status_locked()

    def iter_mjpeg(self) -> Iterator[bytes]:
        stopped_frame = _render_placeholder_jpeg("Camera stopped. Click Start Camera.")
        while True:
            with self._lock:
                running = self._camera_running
                frame_bytes = self._latest_jpeg
                err = self._camera_error

            if not running:
                payload = _render_placeholder_jpeg(err) if err else stopped_frame
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
                )
                time.sleep(0.25)
                continue

            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(0.03)


def create_app(
    config: AppConfig | None = None,
    *,
    session: LiveRecognitionSession | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config or AppConfig()
    active_session = session or LiveRecognitionSession(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        active_session.stop_camera()

    app = FastAPI(title="Live Facial Recognition Web UI", lifespan=lifespan)
    app.state.session = active_session

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return active_session.get_status()

    @app.post("/api/camera/start")
    def start_camera() -> dict[str, Any]:
        return active_session.start_camera()

    @app.post("/api/camera/stop")
    def stop_camera() -> dict[str, Any]:
        return active_session.stop_camera()

    @app.post("/api/settings")
    def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
        return active_session.update_settings(
            blur_faces=payload.blur_faces,
            match_threshold=payload.match_threshold,
        )

    @app.post("/api/snapshot")
    def snapshot() -> dict[str, str]:
        try:
            saved_path = active_session.capture_snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"path": str(saved_path)}

    @app.get("/api/people")
    def list_people() -> list[dict[str, str]]:
        return [person.to_public_dict() for person in active_session.recognizer.list_people()]

    @app.post("/api/people", status_code=status.HTTP_201_CREATED)
    async def enroll_person(
        name: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, str]:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(
                status_code=400,
                detail="Unsupported or corrupted image file. Upload a PNG or JPEG photo.",
            )

        try:
            person = active_session.recognizer.enroll_image(name=name, image_bgr=image_bgr)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return person.to_public_dict()

    @app.get("/api/people/{person_id}/photo")
    def person_photo(person_id: str) -> FileResponse:
        photo_path = active_session.recognizer.get_photo_path(person_id)
        if photo_path is None:
            raise HTTPException(status_code=404, detail="Person photo not found.")
        return FileResponse(photo_path, media_type="image/jpeg")

    @app.delete("/api/people/{person_id}")
    def delete_person(person_id: str) -> dict[str, bool]:
        if not active_session.recognizer.delete_person(person_id):
            raise HTTPException(status_code=404, detail="Person not found.")
        return {"deleted": True}

    @app.get("/video_feed")
    def video_feed() -> StreamingResponse:
        return StreamingResponse(
            active_session.iter_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app


def run_web_server(config: AppConfig) -> None:
    """Launch the Uvicorn server serving the facial recognition Web UI."""
    import uvicorn

    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")
