"""Video capture wrapper and FPS tracking utilities."""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from face_req.config import SourceType


class FrameSource(Protocol):
    """Protocol for frame-producing sources (camera, video file, or test stub)."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return (success, bgr_frame)."""
        ...

    def release(self) -> None:
        """Release underlying capture resources."""
        ...


class FPSTracker:
    """Sliding-window frames-per-second estimator."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self, now: float | None = None) -> float:
        """Record a frame timestamp and return smoothed FPS."""
        ts = time.perf_counter() if now is None else now
        self._timestamps.append(ts)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


class VideoStream:
    """OpenCV VideoCapture wrapper with low-latency threaded reads for live cameras."""

    def __init__(self, source: SourceType, threaded: bool | None = None) -> None:
        self._source = source
        self._is_live = isinstance(source, int) or (
            isinstance(source, str) and source.startswith(("rtsp://", "http://", "https://"))
        )
        self._threaded = self._is_live if threaded is None else threaded

        # Use DirectShow on Windows for faster camera open when opening by index.
        if isinstance(source, int) and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video source: {source!r}")

        self._cap = cap
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_ok = False
        self._latest_frame: np.ndarray | None = None
        self._thread: threading.Thread | None = None

        if self._threaded:
            ok, frame = self._cap.read()
            self._latest_ok = ok
            self._latest_frame = frame
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            with self._lock:
                self._latest_ok = ok
                self._latest_frame = frame
            if not ok:
                time.sleep(0.01)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._threaded:
            return self._cap.read()

        with self._lock:
            if not self._latest_ok or self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def release(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cap.release()

    def __enter__(self) -> VideoStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
