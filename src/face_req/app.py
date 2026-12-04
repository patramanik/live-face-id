"""Main real-time facial detection loop and pipeline helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from face_req.antispoof import KerasMobileNetSpoofDetector, SpoofDetector
from face_req.camera import FPSTracker, FrameSource, VideoStream
from face_req.config import AppConfig
from face_req.detectors import AVAILABLE_BACKENDS, Detection, FaceDetector, create_detector
from face_req.visualizer import annotate_frame


def detect_with_scale(
    detector: FaceDetector,
    frame_bgr: np.ndarray,
    scale: float = 1.0,
) -> list[Detection]:
    """Run face detection, optionally downscaling the frame before inference."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    height, width = frame_bgr.shape[:2]
    if scale >= 0.999:
        return detector.detect(frame_bgr)

    resized = cv2.resize(
        frame_bgr,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_LINEAR,
    )
    inv_scale_x = width / resized.shape[1]
    inv_scale_y = height / resized.shape[0]

    scaled_detections: list[Detection] = []
    for det in detector.detect(resized):
        x, y, w, h = det.bbox
        keypoints = {
            name: (int(round(kx * inv_scale_x)), int(round(ky * inv_scale_y)))
            for name, (kx, ky) in det.keypoints.items()
        }
        mapped = Detection(
            bbox=(
                int(round(x * inv_scale_x)),
                int(round(y * inv_scale_y)),
                int(round(w * inv_scale_x)),
                int(round(h * inv_scale_y)),
            ),
            confidence=det.confidence,
            keypoints=keypoints,
        )
        scaled_detections.append(mapped.clamped(width, height))
    return scaled_detections


def save_snapshot(frame_bgr: np.ndarray, snapshots_dir: Path) -> Path:
    """Save an annotated frame to snapshots_dir with a timestamped filename."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = snapshots_dir / f"face_{stamp}.png"
    if not cv2.imwrite(str(out_path), frame_bgr):
        raise RuntimeError(f"Failed to write snapshot to {out_path}")
    return out_path


def run_pipeline(
    config: AppConfig,
    *,
    source_factory: Callable[[AppConfig], FrameSource] | None = None,
    detector_factory: Callable[[str, AppConfig], FaceDetector] | None = None,
    spoof_detector_factory: Callable[[AppConfig], SpoofDetector | None] | None = None,
) -> int:
    """Execute the live facial detection loop and return the number of frames processed."""
    make_source = source_factory or (lambda cfg: VideoStream(cfg.source))
    make_detector = detector_factory or (
        lambda name, cfg: create_detector(
            name,
            min_confidence=cfg.min_confidence,
            models_dir=cfg.models_dir,
            model_path=cfg.model_path if name == cfg.backend else None,
        )
    )

    def _default_spoof_factory(cfg: AppConfig) -> SpoofDetector | None:
        if not cfg.spoof_check:
            return None
        if not cfg.spoof_model_path.is_file():
            print(
                f"Anti-spoofing model not found at '{cfg.spoof_model_path}'; running without spoof check."
            )
            return None
        return KerasMobileNetSpoofDetector(
            cfg.spoof_model_path,
            spoof_threshold=cfg.spoof_threshold,
            invert_labels=cfg.invert_spoof_labels,
        )

    make_spoof = spoof_detector_factory or _default_spoof_factory

    backend_index = (
        AVAILABLE_BACKENDS.index(config.backend)
        if config.backend in AVAILABLE_BACKENDS
        else 0
    )
    active_backend = config.backend
    blur_faces = config.blur_faces
    fps_tracker = FPSTracker()
    processed_frames = 0

    stream = make_source(config)
    detector = make_detector(active_backend, config)
    spoof_detector = make_spoof(config)

    try:
        while True:
            if config.max_frames is not None and processed_frames >= config.max_frames:
                break

            ok, frame = stream.read()
            if not ok or frame is None:
                break

            if config.mirror and isinstance(config.source, int):
                frame = cv2.flip(frame, 1)

            detections = detect_with_scale(detector, frame, scale=config.scale)
            if spoof_detector is not None and detections:
                detections = spoof_detector.annotate_detections(frame, detections)
            fps = fps_tracker.tick()
            annotated = annotate_frame(
                frame,
                detections,
                fps=fps,
                backend_name=detector.name,
                blur_faces=blur_faces,
                show_keypoints=config.show_keypoints,
            )
            processed_frames += 1

            if not config.headless:
                cv2.imshow(config.window_title, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or Esc
                    break
                if key == ord("s"):
                    saved = save_snapshot(annotated, config.snapshots_dir)
                    print(f"Saved snapshot: {saved}")
                elif key == ord("b"):
                    blur_faces = not blur_faces
                elif key == ord("m"):
                    backend_index = (backend_index + 1) % len(AVAILABLE_BACKENDS)
                    next_backend = AVAILABLE_BACKENDS[backend_index]
                    try:
                        next_detector = make_detector(next_backend, config)
                    except Exception as exc:
                        print(f"Could not switch to '{next_backend}': {exc}")
                    else:
                        detector.close()
                        detector = next_detector
                        active_backend = next_backend
    finally:
        detector.close()
        stream.release()
        if not config.headless:
            cv2.destroyAllWindows()

    return processed_frames
