"""Utilities for Ultralytics YOLOv11 transfer learning with head replacement.

This module relies entirely on the `ultralytics` package for model definition
and training. We keep the footprint minimal: expose helpers to load a
pretrained detector, swap its detection head for a new label space, freeze the
backbone + neck, and stash/restore weights when moving between tasks.

Example:
    from yolo_transfer import (
        load_pretrained_detector,
        rebuild_detection_head,
        freeze_backbone_layers,
        train_head_only,
    )

    model = load_pretrained_detector("yolo11n.pt")
    rebuild_detection_head(model, num_classes=5)
    freeze_backbone_layers(model, train_head_only=True)
    train_head_only(model, data_yaml="data.yaml", epochs=20)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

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


def load_pretrained_detector(weights: str | Path = "yolo11n.pt") -> YOLO:
    """Loads a pretrained YOLOv11 detector using Ultralytics."""
    return YOLO(str(weights))


def _assert_detection_model(model: YOLO) -> DetectionModel:
    core = model.model
    if not isinstance(core, DetectionModel):
        raise TypeError("The loaded model is not a DetectionModel (did you load a classification/segmentation model?).")
    return core


def rebuild_detection_head(model: YOLO, head_cfg: HeadConfig) -> None:
    """Recreates the detection head for a new label space while keeping backbone weights."""

    core = _assert_detection_model(model)
    layers = core.model
    head = layers[-1]

    if Detect is None or not isinstance(head, Detect):
        raise TypeError("YOLO head is not an instance of ultralytics.nn.modules.Detect; cannot rebuild automatically.")

    anchors_match = False
    if head_cfg.anchors is None:
        anchors_match = True
    elif isinstance(head.anchors, torch.Tensor):
        anchors_match = torch.allclose(head.anchors, torch.as_tensor(head_cfg.anchors, dtype=head.anchors.dtype, device=head.anchors.device))

    if head.nc == head_cfg.num_classes and anchors_match:
        head.initialize_biases()  # ensure logits start near zero for new rounds
        return

    if head_cfg.anchors is not None and isinstance(head.anchors, torch.Tensor):
        anchors = torch.as_tensor(head_cfg.anchors, dtype=head.anchors.dtype, device=head.anchors.device)
    else:
        anchors = head.anchors
    new_head = Detect(nc=head_cfg.num_classes, ch=head.ch, anchors=anchors, stride=head.stride)
    new_head.to(next(core.parameters()).device)
    new_head.initialize_biases()
    layers[-1] = new_head


def freeze_backbone_layers(model: YOLO, train_head_only: bool = True) -> None:
    """Sets gradient flags so that only the head (or whole model) updates during training."""

    core = _assert_detection_model(model)
    head = core.model[-1]

    for name, param in core.named_parameters():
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
    **kwargs,
) -> Dict[str, float]:
    """Runs Ultralytics' training loop with the current gradient configuration."""

    device_arg = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    return model.train(data=str(data_yaml), epochs=epochs, lr0=lr0, device=device_arg, **kwargs)
