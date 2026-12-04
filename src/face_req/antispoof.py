"""Face anti-spoofing inference for Keras `.h5` CNN and `.keras` MobileNetV2 models."""

from __future__ import annotations

from dataclasses import dataclass, replace
import io
import json
from pathlib import Path
import threading
from typing import Protocol
import zipfile

import cv2
import numpy as np
import pyfive

from face_req.detectors.base import Detection


DEFAULT_SPOOF_MODEL_PATH = Path("models") / "model_1_gdrive.h5"
DEFAULT_SPOOF_THRESHOLD = 0.5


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
        margin: float = 0.2,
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


@dataclass(frozen=True, slots=True)
class _GraphOp:
    kind: str
    name: str
    inputs: tuple[str, ...]
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None
    stride: int = 1
    padding: str = "same"
    pad_hw: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))
    max_value: float = 6.0


def _fold_bn(
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    epsilon: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    scale = gamma / np.sqrt(var + epsilon)
    shift = beta - mean * scale
    return scale.astype(np.float32), shift.astype(np.float32)


def _extract_face_crop(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin: float = 0.2,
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
    """Runs Keras `.h5` Sequential CNN or `.keras` MobileNetV2 anti-spoof models in NumPy.

    Threshold semantics: `spoof_threshold` is the minimum liveness confidence
    (`live_score = 1.0 - spoof_score`) required to classify a face as `Live`.
    Raising `spoof_threshold` strictly tightens anti-spoofing (requiring higher
    live confidence; otherwise labeling `Spoof`).
    """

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

        if model_path.suffix.lower() == ".keras":
            self._mode = "keras_mobilenet"
            (
                self._input_size,
                self._rescale_scale,
                self._rescale_offset,
                self._backbone_input_name,
                self._backbone_output_name,
                self._ops,
                self._head_params,
            ) = self._load_keras_archive(model_path)
            self._seq_layers: list[dict[str, object]] = []
        else:
            self._mode = "h5_sequential"
            self._input_size, self._seq_layers = self._load_h5_sequential(model_path)
            self._rescale_scale = 1.0 / 255.0
            self._rescale_offset = 0.0
            self._backbone_input_name = ""
            self._backbone_output_name = ""
            self._ops = []
            self._head_params = {}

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
                            "padding": str(lcfg.get("padding", "same")),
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

    @staticmethod
    def _load_keras_archive(model_path: Path) -> tuple[
        tuple[int, int],
        float,
        float,
        str,
        str,
        list[_GraphOp],
        dict[str, np.ndarray],
    ]:
        with zipfile.ZipFile(model_path, "r") as archive:
            cfg = json.loads(archive.read("config.json").decode("utf-8"))
            h5_bytes = archive.read("model.weights.h5")

        h5 = pyfive.File(io.BytesIO(h5_bytes))
        top_layers = cfg["config"]["layers"]

        input_shape = top_layers[0]["config"]["batch_shape"]
        input_h, input_w = int(input_shape[1]), int(input_shape[2])

        rescale_cfg = next(
            l["config"] for l in top_layers if l["class_name"] == "Rescaling"
        )
        rescale_scale = float(rescale_cfg.get("scale", 1.0 / 127.5))
        rescale_offset = float(rescale_cfg.get("offset", -1.0))

        backbone_layer = next(
            l for l in top_layers if l["class_name"] == "Functional"
        )
        mn_layers = backbone_layer["config"]["layers"]
        fn_layers = h5["layers"]["functional"]["layers"]

        counts: dict[str, int] = {}
        prefix_map = {
            "Conv2D": "conv2d",
            "BatchNormalization": "batch_normalization",
            "DepthwiseConv2D": "depthwise_conv2d",
        }
        raw_weights: dict[str, dict[str, np.ndarray]] = {}
        for layer in mn_layers:
            cls_name = layer["class_name"]
            if cls_name not in prefix_map:
                continue
            prefix = prefix_map[cls_name]
            idx = counts.get(prefix, 0)
            counts[prefix] = idx + 1
            h5_key = prefix if idx == 0 else f"{prefix}_{idx}"
            vars_grp = fn_layers[h5_key]["vars"]
            raw_weights[layer["name"]] = {
                vk: np.asarray(vars_grp[vk][()], dtype=np.float32)
                for vk in vars_grp.keys()
            }

        ops: list[_GraphOp] = []
        idx = 1
        while idx < len(mn_layers):
            layer = mn_layers[idx]
            cls_name = layer["class_name"]
            name = layer["name"]
            args = layer["inbound_nodes"][0]["args"]

            if cls_name == "ZeroPadding2D":
                src = args[0]["config"]["keras_history"][0]
                pad = layer["config"]["padding"]
                ops.append(
                    _GraphOp(
                        kind="pad",
                        name=name,
                        inputs=(src,),
                        pad_hw=(
                            (int(pad[0][0]), int(pad[0][1])),
                            (int(pad[1][0]), int(pad[1][1])),
                        ),
                    )
                )
                idx += 1
            elif cls_name == "Add":
                srcs = tuple(it["config"]["keras_history"][0] for it in args[0])
                ops.append(_GraphOp(kind="add", name=name, inputs=srcs))
                idx += 1
            elif cls_name == "ReLU":
                src = args[0]["config"]["keras_history"][0]
                ops.append(
                    _GraphOp(
                        kind="relu6",
                        name=name,
                        inputs=(src,),
                        max_value=float(layer["config"].get("max_value", 6.0)),
                    )
                )
                idx += 1
            elif cls_name in ("Conv2D", "DepthwiseConv2D"):
                src = args[0]["config"]["keras_history"][0]
                kernel = raw_weights[name]["0"]
                bias_arr = raw_weights[name].get("1")
                if bias_arr is None:
                    out_ch = kernel.shape[-1] if cls_name == "Conv2D" else kernel.shape[2]
                    bias_arr = np.zeros(out_ch, dtype=np.float32)
                out_name = name

                if (
                    idx + 1 < len(mn_layers)
                    and mn_layers[idx + 1]["class_name"] == "BatchNormalization"
                ):
                    bn_layer = mn_layers[idx + 1]
                    bn_vars = raw_weights[bn_layer["name"]]
                    scale, shift = _fold_bn(
                        bn_vars["0"],
                        bn_vars["1"],
                        bn_vars["2"],
                        bn_vars["3"],
                        float(bn_layer["config"].get("epsilon", 0.001)),
                    )
                    if cls_name == "Conv2D":
                        kernel = kernel * scale[None, None, None, :]
                    else:
                        kernel = kernel * scale[None, None, :, None]
                    bias_arr = bias_arr * scale + shift
                    out_name = bn_layer["name"]
                    idx += 1

                stride = int(layer["config"]["strides"][0])
                padding = str(layer["config"]["padding"])

                if cls_name == "Conv2D" and kernel.shape[:2] == (1, 1):
                    ops.append(
                        _GraphOp(
                            kind="conv1x1",
                            name=out_name,
                            inputs=(src,),
                            weight=np.ascontiguousarray(kernel.reshape(kernel.shape[2], -1)),
                            bias=bias_arr,
                            stride=stride,
                            padding=padding,
                        )
                    )
                elif cls_name == "Conv2D":
                    ops.append(
                        _GraphOp(
                            kind="conv",
                            name=out_name,
                            inputs=(src,),
                            weight=np.ascontiguousarray(kernel),
                            bias=bias_arr,
                            stride=stride,
                            padding=padding,
                        )
                    )
                else:
                    ops.append(
                        _GraphOp(
                            kind="dwconv",
                            name=out_name,
                            inputs=(src,),
                            weight=np.ascontiguousarray(kernel[:, :, :, 0]),
                            bias=bias_arr,
                            stride=stride,
                            padding=padding,
                        )
                    )
                idx += 1
            else:
                raise ValueError(f"Unsupported layer type in MobileNetV2 backbone: {cls_name}")

        outer_layers = h5["layers"]
        head_params: dict[str, np.ndarray] = {}

        def _load_outer_vars(key: str) -> dict[str, np.ndarray]:
            grp = outer_layers[key]["vars"]
            return {vk: np.asarray(grp[vk][()], dtype=np.float32) for vk in grp.keys()}

        bn0_cfg = next(
            l["config"] for l in top_layers if l["name"] == "batch_normalization"
        )
        bn0_vars = _load_outer_vars("batch_normalization")
        s0, sh0 = _fold_bn(
            bn0_vars["0"],
            bn0_vars["1"],
            bn0_vars["2"],
            bn0_vars["3"],
            float(bn0_cfg.get("epsilon", 0.001)),
        )
        head_params["bn0_scale"] = s0
        head_params["bn0_shift"] = sh0

        dense0_vars = _load_outer_vars("dense")
        head_params["dense0_w"] = np.ascontiguousarray(dense0_vars["0"])
        head_params["dense0_b"] = dense0_vars["1"]

        bn1_cfg = next(
            l["config"] for l in top_layers if l["name"] == "batch_normalization_1"
        )
        bn1_vars = _load_outer_vars("batch_normalization_1")
        s1, sh1 = _fold_bn(
            bn1_vars["0"],
            bn1_vars["1"],
            bn1_vars["2"],
            bn1_vars["3"],
            float(bn1_cfg.get("epsilon", 0.001)),
        )
        head_params["bn1_scale"] = s1
        head_params["bn1_shift"] = sh1

        dense1_vars = _load_outer_vars("dense_1")
        head_params["dense1_w"] = np.ascontiguousarray(dense1_vars["0"])
        head_params["dense1_b"] = dense1_vars["1"]

        return (
            (input_h, input_w),
            rescale_scale,
            rescale_offset,
            mn_layers[0]["name"],
            mn_layers[-1]["name"],
            ops,
            head_params,
        )

    def _forward_h5_sequential(self, rgb_img: np.ndarray) -> float:
        x = rgb_img.astype(np.float32) * self._rescale_scale + self._rescale_offset
        for layer in self._seq_layers:
            kind = layer["kind"]
            if kind == "rescaling":
                x = x * float(layer["scale"]) + float(layer["offset"])  # type: ignore[arg-type]
            elif kind == "conv2d":
                w = layer["weight"]
                b = layer["bias"]
                stride = int(layer["stride"])  # type: ignore[arg-type]
                x = _conv2d_same_numpy(x, w, b, stride=stride)  # type: ignore[arg-type]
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

    def _forward_mobilenet(self, rgb_224: np.ndarray) -> float:
        x = rgb_224.astype(np.float32) * self._rescale_scale + self._rescale_offset
        tensors: dict[str, np.ndarray] = {self._backbone_input_name: x}

        for op in self._ops:
            if op.kind == "conv1x1":
                inp = tensors[op.inputs[0]]
                h, w, c = inp.shape
                assert op.weight is not None and op.bias is not None
                tensors[op.name] = (inp.reshape(-1, c) @ op.weight + op.bias).reshape(
                    h, w, -1
                )
            elif op.kind == "dwconv":
                inp = tensors[op.inputs[0]]
                assert op.weight is not None and op.bias is not None
                if op.padding == "same":
                    inp_p = np.pad(inp, ((1, 1), (1, 1), (0, 0)))
                else:
                    inp_p = inp
                ih, iw, c = inp_p.shape
                st = op.stride
                oh = (ih - 3) // st + 1
                ow = (iw - 3) // st + 1
                out = np.broadcast_to(op.bias, (oh, ow, c)).copy()
                w_dw = op.weight
                for dy in range(3):
                    for dx in range(3):
                        out += (
                            inp_p[dy : dy + oh * st : st, dx : dx + ow * st : st, :]
                            * w_dw[dy, dx, :]
                        )
                tensors[op.name] = out
            elif op.kind == "conv":
                inp = tensors[op.inputs[0]]
                assert op.weight is not None and op.bias is not None
                tensors[op.name] = _conv2d_same_numpy(inp, op.weight, op.bias, stride=op.stride)
            elif op.kind == "relu6":
                tensors[op.name] = np.clip(tensors[op.inputs[0]], 0.0, op.max_value)
            elif op.kind == "pad":
                pt, pb = op.pad_hw[0]
                pl, pr = op.pad_hw[1]
                tensors[op.name] = np.pad(tensors[op.inputs[0]], ((pt, pb), (pl, pr), (0, 0)))
            elif op.kind == "add":
                tensors[op.name] = tensors[op.inputs[0]] + tensors[op.inputs[1]]

        feat = tensors[self._backbone_output_name].mean(axis=(0, 1))
        hp = self._head_params
        feat = feat * hp["bn0_scale"] + hp["bn0_shift"]
        feat = np.maximum(feat @ hp["dense0_w"] + hp["dense0_b"], 0.0)
        feat = feat * hp["bn1_scale"] + hp["bn1_shift"]
        logit = float((feat @ hp["dense1_w"] + hp["dense1_b"])[0])
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))

    def predict_crop(self, face_bgr: np.ndarray) -> SpoofPrediction:
        """Predict whether an already-cropped BGR face image is Spoof or Live."""
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Face crop must not be empty.")

        in_h, in_w = self._input_size
        resized = cv2.resize(face_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        with self._lock:
            if self._mode == "h5_sequential":
                raw_prob = self._forward_h5_sequential(rgb)
            else:
                raw_prob = self._forward_mobilenet(rgb)
            threshold = self._spoof_threshold
            invert = self._invert_labels

        # raw_prob represents P(Spoof) when invert=False, or P(Live) when invert=True.
        spoof_score = (1.0 - raw_prob) if invert else raw_prob
        live_score = 1.0 - spoof_score
        # Require live_score >= threshold to accept as Live; raising threshold is stricter.
        return SpoofPrediction(
            is_spoof=live_score < threshold,
            spoof_score=spoof_score,
        )

    def predict_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        margin: float = 0.2,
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


# Backward-compatible alias
KerasMobileNetSpoofDetector = KerasSpoofDetector
