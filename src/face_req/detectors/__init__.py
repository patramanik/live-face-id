"""Factory and exports for face detector backends."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from face_req.detectors.base import Detection, FaceDetector
from face_req.models import resolve_model_path

if TYPE_CHECKING:
    from face_req.detectors.haar_detector import HaarFaceDetector
    from face_req.detectors.mediapipe_detector import MediaPipeFaceDetector
    from face_req.detectors.yunet_detector import YuNetFaceDetector

AVAILABLE_BACKENDS: tuple[str, ...] = ("mediapipe", "yunet", "haar")

__all__ = [
    "AVAILABLE_BACKENDS",
    "Detection",
    "FaceDetector",
    "HaarFaceDetector",
    "MediaPipeFaceDetector",
    "YuNetFaceDetector",
    "create_detector",
]


def __getattr__(name: str) -> Any:
    if name == "HaarFaceDetector":
        from face_req.detectors.haar_detector import HaarFaceDetector

        return HaarFaceDetector
    if name == "MediaPipeFaceDetector":
        from face_req.detectors.mediapipe_detector import MediaPipeFaceDetector

        return MediaPipeFaceDetector
    if name == "YuNetFaceDetector":
        from face_req.detectors.yunet_detector import YuNetFaceDetector

        return YuNetFaceDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_detector(
    backend: str,
    *,
    min_confidence: float = 0.5,
    models_dir: Path = Path("models"),
    model_path: Path | None = None,
    auto_download: bool = True,
) -> FaceDetector:
    """Instantiate a face detector by backend name."""
    normalized = backend.strip().lower()
    if normalized == "haar":
        from face_req.detectors.haar_detector import HaarFaceDetector

        return HaarFaceDetector(cascade_path=model_path)

    if normalized == "mediapipe":
        from face_req.detectors.mediapipe_detector import MediaPipeFaceDetector

        resolved = resolve_model_path(
            "mediapipe",
            models_dir=models_dir,
            explicit_path=model_path,
            auto_download=auto_download,
        )
        return MediaPipeFaceDetector(model_path=resolved, min_confidence=min_confidence)

    if normalized == "yunet":
        from face_req.detectors.yunet_detector import YuNetFaceDetector

        resolved = resolve_model_path(
            "yunet",
            models_dir=models_dir,
            explicit_path=model_path,
            auto_download=auto_download,
        )
        return YuNetFaceDetector(model_path=resolved, min_confidence=min_confidence)

    raise ValueError(
        f"Unknown detector backend '{backend}'. Choose from: {', '.join(AVAILABLE_BACKENDS)}"
    )
