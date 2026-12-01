"""OpenCV Haar Cascade face detector backend (zero external downloads)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from face_req.detectors.base import Detection


class HaarFaceDetector:
    """CPU-lightweight Haar Cascade face detector bundled with OpenCV."""

    name = "haar"

    def __init__(
        self,
        cascade_path: Path | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (30, 30),
    ) -> None:
        path = (
            str(cascade_path)
            if cascade_path is not None
            else str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        classifier = cv2.CascadeClassifier(path)
        if classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade from '{path}'.")

        self._classifier = classifier
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = min_size

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray, gray)

        faces = self._classifier.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
        )
        if len(faces) == 0:
            return []

        results: list[Detection] = []
        for x, y, w, h in faces:
            det = Detection(bbox=(int(x), int(y), int(w), int(h)), confidence=1.0)
            results.append(det.clamped(width, height))
        return results

    def close(self) -> None:
        """Haar classifier holds no unmanaged resources."""
        return None
