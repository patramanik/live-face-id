"""Model weight registry and on-demand downloader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata for a downloadable detection model."""

    filename: str
    url: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "mediapipe": ModelSpec(
        filename="blaze_face_short_range.tflite",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
        ),
    ),
    "yunet": ModelSpec(
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
    ),
    "sface": ModelSpec(
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
    ),
}


def resolve_model_path(
    backend: str,
    models_dir: Path,
    explicit_path: Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Return a local model path, downloading it if missing and allowed."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Model file not found: {explicit_path}")
        return explicit_path

    if backend not in MODEL_SPECS:
        raise ValueError(f"No external model specification for backend '{backend}'.")

    spec = MODEL_SPECS[backend]
    target = models_dir / spec.filename
    if target.is_file() and target.stat().st_size > 0:
        return target

    if not auto_download:
        raise FileNotFoundError(
            f"Missing model '{target}'. Download it from {spec.url} or enable auto_download."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(target.suffix + ".tmp")
    print(f"Downloading {backend} model to {target}...")
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "live-face-id/0.1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response, tmp_target.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp_target.replace(target)
    except Exception as exc:
        if tmp_target.exists():
            tmp_target.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download {backend} model from {spec.url}: {exc}"
        ) from exc

    return target
