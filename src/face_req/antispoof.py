"""Face anti-spoofing inference for Keras `.h5` CNN models (models/model_1_gdrive.h5)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import threading
from typing import Protocol

import cv2
import numpy as np
import pyfive

from face_req.detectors.base import Detection


DEFAULT_SPOOF_MODEL_PATH = Path("models") / "model_1_gdrive.h5"
DEFAULT_SPOOF_THRESHOLD = 0.75
DEFAULT_FACE_MARGIN = 0.0


@dataclass(frozen=True, slots=True)
class SpoofPrediction:
    """Result of evaluating a face crop for presentation attack (spoof)."""

    is_spoof: bool
    spoof_score: float

    @property
    def live_score(self) -> float:
        return 1.0 - self.spoof_score

    @property
    def label(self) -> str:
        return "Spoof" if self.is_spoof else "Live"


class SpoofDetector(Protocol):
    """Protocol implemented by face anti-spoofing detectors."""

    spoof_threshold: float

    def predict_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        margin: float = DEFAULT_FACE_MARGIN,
    ) -> SpoofPrediction:
        """Predict whether the face inside bbox is Spoof or Live."""
        ...

    def annotate_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        """Return detections updated with is_spoof and spoof_score."""
        ...


def _extract_face_crop(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin: float = DEFAULT_FACE_MARGIN,
) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return frame_bgr

    pad_x = int(round(w * margin))
    pad_y = int(round(h * margin))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr
    return frame_bgr[y1:y2, x1:x2]


def _conv2d_same_numpy(
    inp: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int = 1,
) -> np.ndarray:
    h, w, _ = inp.shape
    kh, kw = weight.shape[:2]
    oh = (h + stride - 1) // stride
    ow = (w + stride - 1) // stride
    ph = max((oh - 1) * stride + kh - h, 0)
    pw = max((ow - 1) * stride + kw - w, 0)
    inp_p = np.pad(inp, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(
        inp_p, (kh, kw), axis=(0, 1)
    )[::stride, ::stride]
    win_flat = np.transpose(win, (0, 1, 3, 4, 2)).reshape(oh * ow, -1)
    w_flat = weight.reshape(-1, weight.shape[-1])
    return (win_flat @ w_flat + bias).reshape(oh, ow, -1)


def _find_h5_dataset(group: pyfive.Group, leaf_name: str) -> np.ndarray:
    """Recursively locate a named weight dataset inside an HDF5 layer group."""
    if leaf_name in group:
        item = group[leaf_name]
        if hasattr(item, "shape"):
            return np.asarray(item[()], dtype=np.float32)
    for key in group.keys():
        child = group[key]
        if isinstance(child, pyfive.Group):
            try:
                return _find_h5_dataset(child, leaf_name)
            except KeyError:
                continue
    raise KeyError(f"Dataset '{leaf_name}' not found in HDF5 group.")


class KerasSpoofDetector:
    """Runs the Keras `.h5` CNN anti-spoof model (`models/model_1_gdrive.h5`) in NumPy."""

    def __init__(
        self,
        model_path: Path = DEFAULT_SPOOF_MODEL_PATH,
        *,
        spoof_threshold: float = DEFAULT_SPOOF_THRESHOLD,
        invert_labels: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Anti-spoofing model not found: {model_path}")
        if not 0.0 <= spoof_threshold <= 1.0:
            raise ValueError("spoof_threshold must be between 0.0 and 1.0")

        self.model_path = model_path
        self._spoof_threshold = float(spoof_threshold)
        self._invert_labels = invert_labels
        self._lock = threading.Lock()
        self._input_size, self._seq_layers = self._load_h5_sequential(model_path)

    @property
    def spoof_threshold(self) -> float:
        return self._spoof_threshold

    @spoof_threshold.setter
    def spoof_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("spoof_threshold must be between 0.0 and 1.0")
        self._spoof_threshold = float(value)

    @property
    def invert_labels(self) -> bool:
        return self._invert_labels

    @invert_labels.setter
    def invert_labels(self, value: bool) -> None:
        self._invert_labels = bool(value)

    @staticmethod
    def _load_h5_sequential(model_path: Path) -> tuple[tuple[int, int], list[dict[str, object]]]:
        with pyfive.File(str(model_path)) as h5:
            raw_cfg = h5.attrs.get("model_config")
            if raw_cfg is None:
                raise ValueError(f"Missing 'model_config' attribute in {model_path}")
            cfg_str = raw_cfg.decode("utf-8") if isinstance(raw_cfg, bytes) else str(raw_cfg)
            cfg = json.loads(cfg_str)

            layers_cfg = cfg["config"]["layers"]
            input_shape = layers_cfg[0]["config"].get("batch_shape") or layers_cfg[0][
                "config"
            ].get("batch_input_shape")
            input_h, input_w = int(input_shape[1]), int(input_shape[2])

            mw = h5["model_weights"]
            seq_layers: list[dict[str, object]] = []
            for layer in layers_cfg[1:]:
                cls_name = layer["class_name"]
                lcfg = layer["config"]
                name = lcfg["name"]

                if cls_name == "Conv2D":
                    grp = mw[name]
                    w = _find_h5_dataset(grp, "kernel")
                    b = (
                        _find_h5_dataset(grp, "bias")
                        if lcfg.get("use_bias", True)
                        else np.zeros(w.shape[-1], dtype=np.float32)
                    )
                    seq_layers.append(
                        {
                            "kind": "conv2d",
                            "weight": np.ascontiguousarray(w),
                            "bias": b,
                            "stride": int(lcfg.get("strides", [1, 1])[0]),
                            "activation": str(lcfg.get("activation", "linear")),
                        }
                    )
                elif cls_name == "MaxPooling2D":
                    seq_layers.append(
                        {
                            "kind": "maxpool2d",
                            "pool_size": int(lcfg.get("pool_size", [2, 2])[0]),
                            "stride": int(lcfg.get("strides", [2, 2])[0]),
                        }
                    )
                elif cls_name == "Flatten":
                    seq_layers.append({"kind": "flatten"})
                elif cls_name == "Dense":
                    grp = mw[name]
                    w = _find_h5_dataset(grp, "kernel")
                    b = (
                        _find_h5_dataset(grp, "bias")
                        if lcfg.get("use_bias", True)
                        else np.zeros(w.shape[-1], dtype=np.float32)
                    )
                    seq_layers.append(
                        {
                            "kind": "dense",
                            "weight": np.ascontiguousarray(w),
                            "bias": b,
                            "activation": str(lcfg.get("activation", "linear")),
                        }
                    )
                elif cls_name == "Rescaling":
                    seq_layers.append(
                        {
                            "kind": "rescaling",
                            "scale": float(lcfg.get("scale", 1.0)),
                            "offset": float(lcfg.get("offset", 0.0)),
                        }
                    )
                elif cls_name in ("Dropout", "InputLayer"):
                    continue
                else:
                    raise ValueError(f"Unsupported layer '{cls_name}' in {model_path}")

            return (input_h, input_w), seq_layers

    def _forward(self, bgr_img: np.ndarray) -> float:
        x = bgr_img.astype(np.float32) * (1.0 / 255.0)
        for layer in self._seq_layers:
            kind = layer["kind"]
            if kind == "rescaling":
                x = x * float(layer["scale"]) + float(layer["offset"])  # type: ignore[arg-type]
            elif kind == "conv2d":
                x = _conv2d_same_numpy(
                    x,
                    layer["weight"],  # type: ignore[arg-type]
                    layer["bias"],  # type: ignore[arg-type]
                    stride=int(layer["stride"]),  # type: ignore[arg-type]
                )
                if layer["activation"] == "relu":
                    np.maximum(x, 0.0, out=x)
            elif kind == "maxpool2d":
                pool = int(layer["pool_size"])  # type: ignore[arg-type]
                st = int(layer["stride"])  # type: ignore[arg-type]
                h, w, c = x.shape
                if pool == 2 and st == 2:
                    h2, w2 = (h // 2) * 2, (w // 2) * 2
                    x = x[:h2, :w2, :].reshape(h2 // 2, 2, w2 // 2, 2, c).max(axis=(1, 3))
                else:
                    oh = (h - pool) // st + 1
                    ow = (w - pool) // st + 1
                    win = np.lib.stride_tricks.sliding_window_view(
                        x, (pool, pool), axis=(0, 1)
                    )[::st, ::st]
                    x = win[:oh, :ow].max(axis=(3, 4))
            elif kind == "flatten":
                x = x.reshape(-1)
            elif kind == "dense":
                x = x @ layer["weight"] + layer["bias"]  # type: ignore[operator]
                act = layer["activation"]
                if act == "relu":
                    np.maximum(x, 0.0, out=x)
                elif act == "sigmoid":
                    return float(1.0 / (1.0 + np.exp(-np.clip(float(x[0]), -60.0, 60.0))))
        return float(1.0 / (1.0 + np.exp(-np.clip(float(x[0]), -60.0, 60.0))))

    def predict_crop(self, face_bgr: np.ndarray) -> SpoofPrediction:
        """Predict whether an already-cropped BGR face image is Spoof or Live."""
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Face crop must not be empty.")

        in_h, in_w = self._input_size
        resized_bgr = cv2.resize(face_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        with self._lock:
            raw_prob = self._forward(resized_bgr)
            threshold = self._spoof_threshold
            invert = self._invert_labels

        spoof_score = (1.0 - raw_prob) if invert else raw_prob
        live_score = 1.0 - spoof_score
        return SpoofPrediction(
            is_spoof=live_score < threshold,
            spoof_score=spoof_score,
        )

    def predict_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        margin: float = DEFAULT_FACE_MARGIN,
    ) -> SpoofPrediction:
        """Crop the face bbox with margin and predict Spoof vs Live."""
        crop = _extract_face_crop(frame_bgr, bbox, margin=margin)
        return self.predict_crop(crop)

    def annotate_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        """Evaluate anti-spoofing on every detected face and return updated detections."""
        if not detections:
            return []
        updated: list[Detection] = []
        for det in detections:
            pred = self.predict_face(frame_bgr, det.bbox)
            updated.append(
                replace(det, is_spoof=pred.is_spoof, spoof_score=pred.spoof_score)
            )
        return updated
