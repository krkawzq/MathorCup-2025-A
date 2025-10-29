"""Seed-aware helpers wrapping the YOLOv5 transfer workflow."""

from __future__ import annotations

import os
import random
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from yolo_v5_transfer import (
    HeadConfig,
    extract_backbone_state,
    freeze_backbone_layers,
    load_backbone_state,
    load_pretrained_detector,
    rebuild_detection_head,
    train_head_only,
)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_head_only_seeded(
    *args: Any,
    seed: Optional[int] = None,
    seed_callback: Optional[Callable[[int], None]] = None,
    **kwargs: Any,
) -> Dict[str, float]:
    if seed is not None:
        _set_global_seed(seed)
        if seed_callback is not None:
            seed_callback(int(seed))

    history = train_head_only(*args, **kwargs)
    return history


__all__ = [
    "HeadConfig",
    "extract_backbone_state",
    "freeze_backbone_layers",
    "load_backbone_state",
    "load_pretrained_detector",
    "rebuild_detection_head",
    "train_head_only",
    "train_head_only_seeded",
]
