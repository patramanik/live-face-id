"""Base interfaces and data structures for facial detection backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class Detection:
    """Standardized face detection result in pixel coordinates.

    Attributes:
        bbox: Bounding box as (x, y, width, height) in image pixels.
        confidence: Detection confidence score in [0.0, 1.0].
        keypoints: Optional named facial landmarks as {name: (x, y)}.
        label: Optional recognized person name (or "Unknown") when matching is active.
        match_score: Optional cosine similarity score from recognition matching.
        is_spoof: Optional anti-spoofing flag (True = spoof/fake, False = real/live).
        spoof_score: Optional raw spoof probability score in [0.0, 1.0].
    """

    bbox: tuple[int, int, int, int]
    confidence: float
    keypoints: dict[str, tuple[int, int]] = field(default_factory=dict)
    label: str | None = None
    match_score: float | None = None
    is_spoof: bool | None = None
    spoof_score: float | None = None

    def clamped(self, frame_width: int, frame_height: int) -> Detection:
        """Return a copy with bbox and keypoints clamped to frame dimensions."""
        x, y, w, h = self.bbox
        x1 = max(0, min(x, frame_width))
        y1 = max(0, min(y, frame_height))
        x2 = max(x1, min(x + w, frame_width))
        y2 = max(y1, min(y + h, frame_height))

        clamped_kp = {
            name: (
                max(0, min(kx, frame_width - 1)) if frame_width > 0 else 0,
                max(0, min(ky, frame_height - 1)) if frame_height > 0 else 0,
            )
            for name, (kx, ky) in self.keypoints.items()
        }
        return Detection(
            bbox=(x1, y1, x2 - x1, y2 - y1),
            confidence=max(0.0, min(1.0, float(self.confidence))),
            keypoints=clamped_kp,
            label=self.label,
            match_score=self.match_score,
            is_spoof=self.is_spoof,
            spoof_score=self.spoof_score,
        )


class FaceDetector(Protocol):
    """Protocol implemented by all face detection backends."""

    name: str

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect faces in a BGR image frame."""
        ...

    def close(self) -> None:
        """Release any backend resources."""
        ...
