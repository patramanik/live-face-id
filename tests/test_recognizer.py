"""Tests for SFaceRecognizer enrollment, gallery persistence, and matching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from face_req.recognizer import SFaceRecognizer


def _make_recognizer(tmp_path: Path) -> SFaceRecognizer:
    models_dir = Path("models")
    try:
        return SFaceRecognizer(
            models_dir=models_dir,
            gallery_dir=tmp_path / "gallery",
            auto_download=False,
        )
    except FileNotFoundError:
        pytest.skip("YuNet/SFace models not present locally")


def test_recognizer_rejects_invalid_enroll_inputs(tmp_path: Path) -> None:
    rec = _make_recognizer(tmp_path)
    blank = np.zeros((160, 160, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="name"):
        rec.enroll_image("   ", blank)

    with pytest.raises(ValueError, match="decoded"):
        rec.enroll_image("Alice", np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="No face detected"):
        rec.enroll_image("Alice", blank)


def test_recognizer_handles_blank_frame_and_threshold_validation(tmp_path: Path) -> None:
    rec = _make_recognizer(tmp_path)
    assert rec.detect_and_recognize(np.empty((0, 0, 3), dtype=np.uint8)) == []
    assert rec.detect_and_recognize(np.zeros((160, 200, 3), dtype=np.uint8)) == []

    with pytest.raises(ValueError):
        rec.match_threshold = 1.5
    rec.match_threshold = 0.45
    assert rec.match_threshold == 0.45


def test_gallery_persistence_roundtrip_and_delete(tmp_path: Path) -> None:
    gallery_dir = tmp_path / "gallery"
    gallery_dir.mkdir(parents=True)
    emb = np.ones((1, 128), dtype=np.float32)
    np.save(gallery_dir / "abc123.npy", emb)
    cv2.imwrite(str(gallery_dir / "abc123.jpg"), np.zeros((40, 40, 3), dtype=np.uint8))
    (gallery_dir / "gallery.json").write_text(
        '[{"id":"abc123","name":"Alice","created_at":"2026-11-30T00:00:00+00:00",'
        '"image_filename":"abc123.jpg","embedding_filename":"abc123.npy"}]',
        encoding="utf-8",
    )

    rec = SFaceRecognizer(
        models_dir=Path("models"),
        gallery_dir=gallery_dir,
        auto_download=False,
    ) if (Path("models") / "face_recognition_sface_2021dec.onnx").is_file() else None
    if rec is None:
        pytest.skip("SFace model not present locally")

    people = rec.list_people()
    assert len(people) == 1
    assert people[0].name == "Alice"
    assert rec.get_photo_path("abc123") is not None

    assert rec.delete_person("abc123") is True
    assert rec.delete_person("abc123") is False
    assert rec.list_people() == []
