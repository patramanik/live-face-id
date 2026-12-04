"""Frame annotation utilities for bounding boxes, keypoints, blur mode, and HUD."""

from __future__ import annotations

import cv2
import numpy as np

from face_req.detectors.base import Detection


_BOX_COLOR = (46, 204, 113)  # Emerald green (BGR)
_MATCH_COLOR = (255, 210, 48)  # Bright cyan-blue for matched target (BGR)
_UNKNOWN_COLOR = (56, 165, 255)  # Warm amber for unknown face (BGR)
_SPOOF_COLOR = (48, 59, 255)  # Alert red for spoofed face (BGR)
_KEYPOINT_COLOR = (0, 215, 255)  # Gold (BGR)
_TEXT_COLOR = (255, 255, 255)
_HUD_BG = (20, 24, 30)


def apply_face_blur(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
    """Apply an in-place Gaussian blur to a face bounding box."""
    x, y, w, h = bbox
    if w <= 1 or h <= 1:
        return

    height, width = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    kx = max(15, ((x2 - x1) // 3) | 1)
    ky = max(15, ((y2 - y1) // 3) | 1)
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kx, ky), 0)


def annotate_frame(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    *,
    fps: float = 0.0,
    backend_name: str = "",
    blur_faces: bool = False,
    show_keypoints: bool = True,
) -> np.ndarray:
    """Return a copy of frame_bgr annotated with face boxes, HUD, and optional blur."""
    canvas = frame_bgr.copy()

    for det in detections:
        x, y, w, h = det.bbox
        if w <= 0 or h <= 0:
            continue

        if blur_faces:
            apply_face_blur(canvas, det.bbox)

        if det.is_spoof is True:
            box_color = _SPOOF_COLOR
            spoof_pct = f" {det.spoof_score * 100:.0f}%" if det.spoof_score is not None else ""
            if det.label is not None and det.label != "Unknown":
                label = f"Spoof{spoof_pct} | {det.label}"
            else:
                label = f"Spoof{spoof_pct}"
        else:
            if det.is_spoof is False:
                live_pct = (
                    f" {(1.0 - det.spoof_score) * 100:.0f}%"
                    if det.spoof_score is not None
                    else ""
                )
                prefix = f"Live{live_pct} | "
            else:
                prefix = ""
            if det.label is not None:
                is_known = det.label != "Unknown"
                box_color = _MATCH_COLOR if is_known else _UNKNOWN_COLOR
                if det.match_score is not None and is_known:
                    label = f"{prefix}{det.label} ({det.match_score:.2f})"
                else:
                    label = f"{prefix}{det.label}"
            else:
                box_color = _BOX_COLOR
                label = f"{prefix}{det.confidence * 100:.0f}%"

        cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        label_top = max(0, y - th - baseline - 6)
        cv2.rectangle(
            canvas,
            (x, label_top),
            (x + tw + 10, label_top + th + baseline + 6),
            box_color,
            cv2.FILLED,
        )
        label_text_color = (255, 255, 255) if det.is_spoof is True else (15, 20, 15)
        cv2.putText(
            canvas,
            label,
            (x + 5, label_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            label_text_color,
            1,
            cv2.LINE_AA,
        )

        if show_keypoints and det.keypoints:
            for kx, ky in det.keypoints.values():
                cv2.circle(canvas, (kx, ky), 3, _KEYPOINT_COLOR, cv2.FILLED, cv2.LINE_AA)

    matched_names = sorted(
        {
            det.label
            for det in detections
            if det.label is not None and det.label != "Unknown" and det.is_spoof is not True
        }
    )
    spoof_detected = any(det.is_spoof is True for det in detections)
    hud_line = f"FPS: {fps:4.1f} | Faces: {len(detections)}"
    if backend_name:
        hud_line += f" | {backend_name}"
    if matched_names:
        hud_line += f" | Match: {', '.join(matched_names)}"
    if spoof_detected:
        hud_line += " | SPOOF ALERT"
    if blur_faces:
        hud_line += " | BLUR"

    (hw, hh), h_base = cv2.getTextSize(hud_line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(canvas, (8, 8), (20 + hw, 22 + hh + h_base), _HUD_BG, cv2.FILLED)
    cv2.putText(
        canvas,
        hud_line,
        (14, 16 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        _TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    return canvas
