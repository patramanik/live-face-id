"""Tests for frame annotation and privacy blur rendering."""

from __future__ import annotations

import numpy as np

from face_req.detectors.base import Detection
from face_req.visualizer import annotate_frame, apply_face_blur


def test_apply_face_blur_modifies_only_roi() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Create a checkerboard inside the target region so blur alters pixel values.
    frame[20:60, 20:60] = 0
    frame[20:60:2, 20:60:2] = 255
    before_outside = frame[0:15, 0:15].copy()
    before_roi = frame[20:60, 20:60].copy()

    apply_face_blur(frame, (20, 20, 40, 40))

    assert np.array_equal(frame[0:15, 0:15], before_outside)
    assert not np.array_equal(frame[20:60, 20:60], before_roi)


def test_annotate_frame_preserves_input_and_draws_overlay() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    original = frame.copy()
    detections = [
        Detection(
            bbox=(30, 30, 50, 50),
            confidence=0.92,
            keypoints={"left_eye": (45, 45), "right_eye": (65, 45)},
        )
    ]

    annotated = annotate_frame(
        frame,
        detections,
        fps=29.5,
        backend_name="mediapipe",
        blur_faces=False,
        show_keypoints=True,
    )

    assert np.array_equal(frame, original)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0


def test_annotate_frame_renders_recognized_and_unknown_labels() -> None:
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    detections = [
        Detection(bbox=(20, 40, 60, 60), confidence=0.95, label="Alice", match_score=0.68),
        Detection(bbox=(120, 40, 60, 60), confidence=0.90, label="Unknown", match_score=0.18),
    ]

    annotated = annotate_frame(frame, detections, fps=30.0, backend_name="yunet+sface")
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0


def test_annotate_frame_renders_spoof_and_real_overlays() -> None:
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    detections = [
        Detection(
            bbox=(20, 40, 60, 60),
            confidence=0.95,
            label="Alice",
            match_score=0.72,
            is_spoof=False,
            spoof_score=0.12,
        ),
        Detection(
            bbox=(120, 40, 60, 60),
            confidence=0.93,
            label="Alice",
            match_score=0.68,
            is_spoof=True,
            spoof_score=0.91,
        ),
    ]

    annotated = annotate_frame(frame, detections, fps=25.0, backend_name="yunet+sface")
    assert annotated.shape == frame.shape
    # Spoof box should draw strong red channel pixels around the second bbox.
    assert int(annotated[40:100, 120:180, 2].max()) > 200
