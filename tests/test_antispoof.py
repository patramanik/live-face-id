"""Tests for KerasSpoofDetector (.h5 and .keras) and strictness threshold behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from face_req.antispoof import DEFAULT_SPOOF_MODEL_PATH, KerasSpoofDetector
from face_req.detectors.base import Detection


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        KerasSpoofDetector(tmp_path / "missing.h5")


def test_default_h5_model_inference_labels_and_strict_threshold() -> None:
    if not DEFAULT_SPOOF_MODEL_PATH.is_file():
        pytest.skip("model_1_gdrive.h5 not present locally")

    detector = KerasSpoofDetector(DEFAULT_SPOOF_MODEL_PATH, spoof_threshold=0.5)
    inverted = KerasSpoofDetector(
        DEFAULT_SPOOF_MODEL_PATH, spoof_threshold=0.5, invert_labels=False
    )

    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    pred = detector.predict_face(frame, (80, 40, 120, 120))
    pred_inv = inverted.predict_face(frame, (80, 40, 120, 120))

    assert 0.0 <= pred.spoof_score <= 1.0
    assert abs((pred.spoof_score + pred_inv.spoof_score) - 1.0) < 1e-5
    assert pred.label in ("Live", "Spoof")

    # Raising spoof_threshold must be strictly harder to pass as Live (never flip Spoof -> Live).
    low_thresh = KerasSpoofDetector(DEFAULT_SPOOF_MODEL_PATH, spoof_threshold=0.0)
    high_thresh = KerasSpoofDetector(DEFAULT_SPOOF_MODEL_PATH, spoof_threshold=0.999999)
    assert low_thresh.predict_face(frame, (80, 40, 120, 120)).is_spoof is False
    if pred.live_score < 0.999999:
        assert high_thresh.predict_face(frame, (80, 40, 120, 120)).is_spoof is True

    dets = [Detection(bbox=(80, 40, 120, 120), confidence=0.95)]
    annotated = detector.annotate_detections(frame, dets)
    assert len(annotated) == 1
    assert annotated[0].is_spoof == pred.is_spoof
    assert annotated[0].spoof_score == pytest.approx(pred.spoof_score)

    with pytest.raises(ValueError):
        detector.spoof_threshold = 1.5
    with pytest.raises(ValueError):
        detector.predict_crop(np.empty((0, 0, 3), dtype=np.uint8))


def test_keras_mobilenet_archive_still_supported() -> None:
    keras_path = Path("models") / "best_mobilenet_v2.keras"
    if not keras_path.is_file():
        pytest.skip("best_mobilenet_v2.keras not present locally")

    detector = KerasSpoofDetector(keras_path, spoof_threshold=0.5, invert_labels=True)
    pred = detector.predict_crop(np.full((224, 224, 3), 128, dtype=np.uint8))
    assert 0.0 <= pred.spoof_score <= 1.0
    assert pred.label in ("Live", "Spoof")
