"""Headless pipeline, scaling, snapshot, and FPS tracker tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from face_req.app import detect_with_scale, run_pipeline, save_snapshot
from face_req.camera import FPSTracker
from face_req.config import AppConfig
from face_req.detectors.base import Detection


class _StubSource:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


class _StubDetector:
    name = "stub"

    def __init__(self) -> None:
        self.calls = 0
        self.last_shape: tuple[int, ...] | None = None
        self.closed = False

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.calls += 1
        self.last_shape = frame_bgr.shape
        return [Detection(bbox=(10, 12, 20, 24), confidence=0.88, keypoints={"nose_tip": (20, 24)})]

    def close(self) -> None:
        self.closed = True


def test_detect_with_scale_maps_coordinates_back() -> None:
    detector = _StubDetector()
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    detections = detect_with_scale(detector, frame, scale=0.5)

    assert detector.last_shape == (100, 200, 3)
    assert len(detections) == 1
    assert detections[0].bbox == (20, 24, 40, 48)
    assert detections[0].keypoints["nose_tip"] == (40, 48)


def test_fps_tracker_computes_rate() -> None:
    tracker = FPSTracker(window_size=5)
    assert tracker.tick(now=1.0) == 0.0
    assert abs(tracker.tick(now=1.05) - 20.0) < 1e-6
    assert abs(tracker.tick(now=1.10) - 20.0) < 1e-6


def test_save_snapshot_writes_png(tmp_path: Path) -> None:
    frame = np.full((60, 80, 3), 128, dtype=np.uint8)
    saved = save_snapshot(frame, tmp_path)
    assert saved.is_file()
    assert saved.suffix == ".png"
    assert saved.stat().st_size > 0


def test_run_pipeline_headless_processes_frames_and_cleans_up() -> None:
    frames = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(5)]
    source = _StubSource(frames)
    detector = _StubDetector()

    cfg = AppConfig(backend="mediapipe", max_frames=3, headless=True)
    processed = run_pipeline(
        cfg,
        source_factory=lambda _cfg: source,
        detector_factory=lambda _name, _cfg: detector,
    )

    assert processed == 3
    assert detector.calls == 3
    assert detector.closed is True
    assert source.released is True


def test_run_pipeline_headless_invokes_spoof_detector() -> None:
    class _FakeSpoof:
        spoof_threshold = 0.5

        def __init__(self) -> None:
            self.calls = 0

        def predict_face(self, frame_bgr, bbox, margin=0.2):  # type: ignore[no-untyped-def]
            raise AssertionError("Not expected")

        def annotate_detections(self, frame_bgr, detections):  # type: ignore[no-untyped-def]
            self.calls += 1
            return [
                Detection(
                    bbox=d.bbox,
                    confidence=d.confidence,
                    keypoints=d.keypoints,
                    is_spoof=False,
                    spoof_score=0.1,
                )
                for d in detections
            ]

    frames = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(2)]
    source = _StubSource(frames)
    detector = _StubDetector()
    spoof = _FakeSpoof()

    cfg = AppConfig(backend="mediapipe", max_frames=2, headless=True, spoof_check=True)
    processed = run_pipeline(
        cfg,
        source_factory=lambda _cfg: source,
        detector_factory=lambda _name, _cfg: detector,
        spoof_detector_factory=lambda _cfg: spoof,
    )

    assert processed == 2
    assert spoof.calls == 2
