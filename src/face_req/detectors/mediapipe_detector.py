"""MediaPipe Tasks FaceDetector backend."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from face_req.detectors.base import Detection


_KEYPOINT_NAMES = (
    "right_eye",
    "left_eye",
    "nose_tip",
    "mouth_center",
    "right_ear",
    "left_ear",
)


class MediaPipeFaceDetector:
    """Fast, accurate face detector powered by MediaPipe Tasks Vision."""

    name = "mediapipe"

    def __init__(self, model_path: Path, min_confidence: float = 0.5) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._detector.detect(mp_image)

        detections: list[Detection] = []
        for item in result.detections:
            box = item.bounding_box
            score = item.categories[0].score if item.categories else 0.0

            keypoints: dict[str, tuple[int, int]] = {}
            if item.keypoints:
                for idx, kp in enumerate(item.keypoints):
                    if kp.x is None or kp.y is None:
                        continue
                    label = _KEYPOINT_NAMES[idx] if idx < len(_KEYPOINT_NAMES) else f"kp_{idx}"
                    keypoints[label] = (int(round(kp.x * width)), int(round(kp.y * height)))

            det = Detection(
                bbox=(int(box.origin_x), int(box.origin_y), int(box.width), int(box.height)),
                confidence=float(score),
                keypoints=keypoints,
            )
            detections.append(det.clamped(width, height))
        return detections

    def close(self) -> None:
        self._detector.close()
