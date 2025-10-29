"""Seed-aware helpers that wrap the YOLOv8 head-only transfer workflow.

This module keeps the original API surface from ``yolo_v8_transfer`` intact
while exposing a variant of ``train_head_only`` that accepts a reproducibility
seed. Existing files remain untouched so that prior experiments can be
reproduced without modification.
"""

from __future__ import annotations

import os
import random
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from yolo_v8_transfer import (
    HeadConfig,
    extract_backbone_state,
    freeze_backbone_layers,
    load_backbone_state,
    load_pretrained_detector,
    rebuild_detection_head,
    train_head_only,
)


def _set_global_seed(seed: int) -> None:
    """Sets common RNG seeds for PyTorch, NumPy, and Python random."""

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
    """Runs head-only training, optionally fixing RNG seeds first.

    Parameters
    ----------
    seed:
        When provided, all major RNG sources (Python ``random``, NumPy,
        PyTorch CPU/GPU) are seeded prior to training to improve reproducibility.
        Leave ``None`` to preserve stochastic defaults.
    seed_callback:
        Optional hook invoked with the seed that was applied. Useful for logging.
    *args, **kwargs:
        Forwarded to :func:`train_head_only`.
    """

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
