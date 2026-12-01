"""OpenCV YuNet (FaceDetectorYN) backend."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from face_req.detectors.base import Detection


class YuNetFaceDetector:
    """Lightweight ONNX face detector built into modern OpenCV."""

    name = "yunet"

    def __init__(
        self,
        model_path: Path,
        min_confidence: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"YuNet model not found: {model_path}")

        self._input_size: tuple[int, int] = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            model=str(model_path),
            config="",
            input_size=self._input_size,
            score_threshold=min_confidence,
            nms_threshold=nms_threshold,
            top_k=top_k,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        if (width, height) != self._input_size:
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)

        _, raw_faces = self._detector.detect(frame_bgr)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[Detection] = []
        for row in raw_faces:
            x, y, w, h = (int(round(v)) for v in row[:4])
            keypoints = {
                "right_eye": (int(round(row[4])), int(round(row[5]))),
                "left_eye": (int(round(row[6])), int(round(row[7]))),
                "nose_tip": (int(round(row[8])), int(round(row[9]))),
                "right_mouth": (int(round(row[10])), int(round(row[11]))),
                "left_mouth": (int(round(row[12])), int(round(row[13]))),
            }
            score = float(row[14])
            det = Detection(bbox=(x, y, w, h), confidence=score, keypoints=keypoints)
            results.append(det.clamped(width, height))
        return results

    def close(self) -> None:
        return None
