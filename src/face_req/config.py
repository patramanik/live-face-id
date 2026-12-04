"""Runtime configuration and CLI argument parsing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Union


SourceType = Union[int, str]


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Configuration for the live facial detection pipeline."""

    source: SourceType = 0
    backend: str = "mediapipe"
    min_confidence: float = 0.5
    scale: float = 1.0
    blur_faces: bool = False
    show_keypoints: bool = True
    mirror: bool = True
    window_title: str = "Live Facial Detection"
    snapshots_dir: Path = Path("snapshots")
    models_dir: Path = Path("models")
    gallery_dir: Path = Path("known_faces")
    model_path: Path | None = None
    max_frames: int | None = None
    headless: bool = False
    web: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    match_threshold: float = 0.363
    spoof_check: bool = True
    spoof_model_path: Path = Path("models") / "model_1_gdrive.h5"
    spoof_threshold: float = 0.5
    invert_spoof_labels: bool = True
    block_spoof_uploads: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0")
        if not 0.1 <= self.scale <= 1.0:
            raise ValueError("scale must be between 0.1 and 1.0")
        if not 0.0 <= self.match_threshold <= 1.0:
            raise ValueError("match_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.spoof_threshold <= 1.0:
            raise ValueError("spoof_threshold must be between 0.0 and 1.0")


def parse_source(raw: str) -> SourceType:
    """Parse camera index integer or video file/stream path."""
    stripped = raw.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def parse_args(argv: list[str] | None = None) -> AppConfig:
    """Parse command-line arguments into an AppConfig."""
    parser = argparse.ArgumentParser(
        prog="face_req",
        description="Real-time facial detection using Python, MediaPipe, and OpenCV.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0) or path/URL to a video file or stream.",
    )
    parser.add_argument(
        "--backend",
        default="mediapipe",
        choices=("mediapipe", "yunet", "haar"),
        help="Face detection backend to use (default: mediapipe).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold in [0.0, 1.0] (default: 0.5).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Downscale factor in [0.1, 1.0] applied before inference (default: 1.0).",
    )
    parser.add_argument(
        "--blur",
        action="store_true",
        help="Start with privacy face-blur enabled.",
    )
    parser.add_argument(
        "--no-keypoints",
        action="store_true",
        help="Hide facial landmarks/keypoints overlay.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring for webcam feeds.",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=Path("snapshots"),
        help="Directory to save captured frames (default: snapshots).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory for downloaded/local detection model weights (default: models).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Explicit path to a detector model file (.tflite/.task/.onnx/.xml).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run detection loop without opening an OpenCV GUI window.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the browser Web UI for uploading person photos and live recognition.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for the Web UI server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the Web UI server (default: 8000).",
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=Path("known_faces"),
        help="Directory to store registered person photos and embeddings (default: known_faces).",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.363,
        help="Cosine similarity threshold for person recognition in [0.0, 1.0] (default: 0.363).",
    )
    parser.add_argument(
        "--no-spoof",
        action="store_true",
        help="Disable MobileNetV2 anti-spoofing detection.",
    )
    parser.add_argument(
        "--spoof-model-path",
        type=Path,
        default=Path("models") / "model_1_gdrive.h5",
        help="Path to Keras `.h5` or `.keras` anti-spoofing model (default: models/model_1_gdrive.h5).",
    )
    parser.add_argument(
        "--spoof-threshold",
        type=float,
        default=0.5,
        help="Minimum live-confidence threshold in [0.0, 1.0]; higher is stricter (default: 0.5).",
    )
    parser.add_argument(
        "--invert-spoof-labels",
        action="store_true",
        help="Flip spoof model output polarity (treat raw score >= 0.5 as Live instead of Spoof).",
    )
    parser.add_argument(
        "--allow-spoof-uploads",
        action="store_true",
        help="Allow registering uploaded photos even if flagged as spoof.",
    )

    ns = parser.parse_args(argv)
    return AppConfig(
        source=parse_source(ns.source),
        backend=ns.backend,
        min_confidence=ns.min_confidence,
        scale=ns.scale,
        blur_faces=ns.blur,
        show_keypoints=not ns.no_keypoints,
        mirror=not ns.no_mirror,
        snapshots_dir=ns.snapshots_dir,
        models_dir=ns.models_dir,
        gallery_dir=ns.gallery_dir,
        model_path=ns.model_path,
        max_frames=ns.max_frames,
        headless=ns.headless,
        web=ns.web,
        host=ns.host,
        port=ns.port,
        match_threshold=ns.match_threshold,
        spoof_check=not ns.no_spoof,
        spoof_model_path=ns.spoof_model_path,
        spoof_threshold=ns.spoof_threshold,
        invert_spoof_labels=not ns.invert_spoof_labels,
        block_spoof_uploads=not ns.allow_spoof_uploads,
    )
