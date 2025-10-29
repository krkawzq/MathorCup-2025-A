"""Utilities for Ultralytics YOLOv5 transfer learning with head replacement.

This module mirrors the YOLOv8 helper utilities but targets YOLOv5 weights,
which use anchor-based detection heads. The intent is to keep the workflow
consistent so ablation experiments can compare YOLOv5, YOLOv8, and YOLOv11
under the same training script.

Example:
    from yolo_v5_transfer import (
        HeadConfig,
        freeze_backbone_layers,
        load_pretrained_detector,
        rebuild_detection_head,
        train_head_only,
    )

    model = load_pretrained_detector("yolov5n.pt")
    rebuild_detection_head(model, HeadConfig(num_classes=5))
    freeze_backbone_layers(model, train_head_only=True)
    train_head_only(model, data_yaml="data.yaml", epochs=20)
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

try:
    from ultralytics.nn.modules import Detect
except ImportError:  # pragma: no cover
    Detect = None  # type: ignore[assignment]


@dataclass
class HeadConfig:
    """Configuration for a detection head tied to a specific label space."""

    num_classes: int
    anchors: Optional[Iterable[Iterable[float]]] = None


def load_pretrained_detector(weights: str | Path = "yolov5n.pt") -> YOLO:
    """Loads a pretrained YOLOv5 detector using Ultralytics."""
    return YOLO(str(weights))


def _assert_detection_model(model: YOLO) -> DetectionModel:
    core = model.model
    if not isinstance(core, DetectionModel):
        raise TypeError(
            "The loaded model is not a DetectionModel (did you load a classification/segmentation model?)."
        )
    return core


def rebuild_detection_head(model: YOLO, head_cfg: HeadConfig) -> None:
    """Recreates the detection head for a new label space while keeping backbone weights."""
    core = _assert_detection_model(model)
    layers = core.model
    head = layers[-1]

    if Detect is None or not isinstance(head, Detect):
        raise TypeError(
            "YOLO head is not an instance of ultralytics.nn.modules.Detect; cannot rebuild automatically."
        )

    channels = list(_extract_head_channels(head))

    anchors = head_cfg.anchors
    if anchors is None:
        anchors = getattr(head, "anchors", None)

    if getattr(head, "nc", None) == head_cfg.num_classes and anchors is getattr(head, "anchors", None):
        _init_head_biases(head)
        return

    detect_kwargs: Dict[str, object] = {"nc": head_cfg.num_classes, "ch": channels}
    if anchors is not None:
        detect_kwargs["anchors"] = anchors

    for attr in ("stride", "inplace", "dfl", "reg_max"):
        value = getattr(head, attr, None)
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        detect_kwargs[attr] = value

    detect_sig = inspect.signature(Detect.__init__)
    allowed_keys = {name for name in detect_sig.parameters if name != "self"}
    filtered_kwargs = {k: v for k, v in detect_kwargs.items() if k in allowed_keys}

    new_head = Detect(**filtered_kwargs)
    new_head.to(next(core.parameters()).device)
    if hasattr(head, "stride"):
        stride_value = getattr(head, "stride")
        if isinstance(stride_value, torch.Tensor):
            new_head.stride = stride_value.clone()
        elif stride_value is not None:
            new_head.stride = torch.as_tensor(
                stride_value, dtype=torch.float32, device=new_head.stride.device
            )
    if anchors is not None and hasattr(new_head, "anchors"):
        if isinstance(anchors, torch.Tensor):
            new_head.anchors = anchors.clone()
        else:
            new_head.anchors = torch.tensor(anchors, dtype=torch.float32, device=new_head.stride.device)
    _init_head_biases(new_head)
    layers[-1] = new_head

    existing_names = getattr(core, "names", None)
    if isinstance(existing_names, dict) and existing_names:
        base_names = list(existing_names.values())
        new_names = {
            idx: (base_names[idx] if idx < len(base_names) else f"class_{idx}")
            for idx in range(head_cfg.num_classes)
        }
    else:
        new_names = {idx: f"class_{idx}" for idx in range(head_cfg.num_classes)}
    core.names = new_names


def freeze_backbone_layers(model: YOLO, train_head_only: bool = True) -> None:
    """Sets gradient flags so that only the head (or whole model) updates during training."""

    core = _assert_detection_model(model)
    head = core.model[-1]

    for _, param in core.named_parameters():
        param.requires_grad = not train_head_only

    if train_head_only:
        for param in head.parameters():
            param.requires_grad = True


def extract_backbone_state(model: YOLO) -> Dict[str, torch.Tensor]:
    """Returns a state_dict containing only backbone + neck weights."""

    core = _assert_detection_model(model)
    state = core.state_dict()
    head_index = len(core.model) - 1
    head_prefix = f"model.{head_index}."
    return {k: v.clone() for k, v in state.items() if not k.startswith(head_prefix)}


def load_backbone_state(model: YOLO, state_dict: Dict[str, torch.Tensor]) -> None:
    """Loads backbone + neck weights into the current model (head remains untouched)."""

    core = _assert_detection_model(model)
    result = core.load_state_dict(state_dict, strict=False)
    unexpected = [key for key in result.unexpected_keys if not key.startswith("model.")]
    if unexpected:
        raise ValueError(f"Unexpected keys when loading backbone weights: {unexpected}")


def train_head_only(
    model: YOLO,
    data_yaml: str | Path,
    epochs: int = 50,
    lr0: float = 1e-3,
    device: Optional[str] = None,
    stream: bool = False,
    progress_printer: Optional[Callable[[Dict[str, float]], None]] = None,
    **kwargs,
) -> Dict[str, float]:
    """Runs Ultralytics' training loop with the current gradient configuration."""

    device_arg = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if stream:
        print(
            "Ultralytics train loop streams logs to stdout/log files; stream=True is not supported."
        )
    history = model.train(data=str(data_yaml), epochs=epochs, lr0=lr0, device=device_arg, **kwargs)

    if progress_printer is not None and isinstance(history, dict):
        progress_printer({k: float(v) for k, v in history.items() if isinstance(v, (float, int))})
    return history


def _extract_head_channels(head: Detect) -> Iterable[int]:
    ch = getattr(head, "ch", None)
    if isinstance(ch, (list, tuple)) and ch:
        return list(map(int, ch))

    cv2_blocks = getattr(head, "cv2", None)
    if cv2_blocks is None:
        raise AttributeError("Cannot infer channels: `Detect` head lacks `ch` and `cv2` attributes.")

    channels: list[int] = []
    for block in cv2_blocks:
        input_channels: Optional[int] = None
        for submodule in block.modules():
            if isinstance(submodule, torch.nn.Conv2d):
                input_channels = int(submodule.in_channels)
                break
        if input_channels is None:
            raise AttributeError("Cannot infer channels: no Conv2d layer found inside a `cv2` block.")
        channels.append(input_channels)
    return channels


def _init_head_biases(head: Detect) -> None:
    if hasattr(head, "initialize_biases"):
        head.initialize_biases()
    elif hasattr(head, "bias_init"):
        head.bias_init()


__all__ = [
    "HeadConfig",
    "extract_backbone_state",
    "freeze_backbone_layers",
    "load_backbone_state",
    "load_pretrained_detector",
    "rebuild_detection_head",
    "train_head_only",
]
