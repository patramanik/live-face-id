"""Tests for detection data structures, config parsing, and detector backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from face_req.config import AppConfig, parse_args
from face_req.detectors import Detection, HaarFaceDetector, create_detector
from face_req.models import resolve_model_path


def test_detection_clamped_bounds() -> None:
    det = Detection(
        bbox=(-10, -5, 100, 80),
        confidence=1.4,
        keypoints={"left_eye": (-3, 20), "right_eye": (150, 90)},
    )
    clamped = det.clamped(frame_width=64, frame_height=48)
    assert clamped.bbox == (0, 0, 64, 48)
    assert clamped.confidence == 1.0
    assert clamped.keypoints["left_eye"] == (0, 20)
    assert clamped.keypoints["right_eye"] == (63, 47)


def test_parse_args_and_validation() -> None:
    cfg = parse_args(["--source", "1", "--backend", "yunet", "--scale", "0.5", "--blur"])
    assert cfg.source == 1
    assert cfg.backend == "yunet"
    assert cfg.scale == 0.5
    assert cfg.blur_faces is True

    video_cfg = parse_args(["--source", "sample.mp4", "--no-mirror"])
    assert video_cfg.source == "sample.mp4"
    assert video_cfg.mirror is False

    with pytest.raises(ValueError):
        AppConfig(min_confidence=1.5)
    with pytest.raises(ValueError):
        AppConfig(scale=0.05)


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError, match="Unknown detector backend"):
        create_detector("unknown_backend")


def test_haar_detector_handles_empty_and_blank_frames() -> None:
    detector = HaarFaceDetector()
    try:
        assert detector.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        assert detector.detect(blank) == []
    finally:
        detector.close()


def test_resolve_model_path_missing_without_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_model_path("mediapipe", models_dir=tmp_path, auto_download=False)

    with pytest.raises(FileNotFoundError):
        resolve_model_path("yunet", models_dir=tmp_path, explicit_path=tmp_path / "nope.onnx")


@pytest.mark.parametrize("backend", ["mediapipe", "yunet"])
def test_model_backed_detectors_run_on_blank_frame(backend: str) -> None:
    models_dir = Path("models")
    try:
        detector = create_detector(backend, models_dir=models_dir, auto_download=False)
    except FileNotFoundError:
        pytest.skip(f"Model for {backend} not present locally")

    try:
        assert detector.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []
        blank = np.zeros((160, 240, 3), dtype=np.uint8)
        assert detector.detect(blank) == []
    finally:
        detector.close()
