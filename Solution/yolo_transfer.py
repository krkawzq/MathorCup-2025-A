"""
Utilities for Ultralytics YOLOv11 transfer learning with head replacement
+ Strategy-A soft alignment (per-image Top-4 keep, rest kept with probability p).

- Train head only first (freeze backbone+neck), then full fine-tune.
- Use a batch callback to down-weight non-Top-4 GT by stochastic keep (p).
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
    # Ultralytics YOLOv11 is anchor-free; this field is kept for API compatibility.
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

    channels = list(_extract_head_channels(head))

    # If same class count, just reset biases.
    if getattr(head, "nc", None) == head_cfg.num_classes:
        _init_head_biases(head)
        return

    detect_kwargs: Dict[str, object] = {"nc": head_cfg.num_classes, "ch": channels}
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
            new_head.stride = torch.as_tensor(stride_value, dtype=torch.float32, device=new_head.stride.device)
    _init_head_biases(new_head)
    layers[-1] = new_head

    # Sync class meta for Ultralytics workflows
    existing_names = getattr(core, "names", None)
    if isinstance(existing_names, dict) and existing_names:
        base_names = list(existing_names.values())
        new_names = {i: (base_names[i] if i < len(base_names) else f"class_{i}") for i in range(head_cfg.num_classes)}
    else:
        new_names = {i: f"class_{i}" for i in range(head_cfg.num_classes)}
    core.names = new_names


def freeze_backbone_layers(model: YOLO, train_head_only: bool = True) -> None:
    """Sets gradient flags so that only the head (or whole model) updates during training."""
    core = _assert_detection_model(model)
    head = core.model[-1]

    for _, p in core.named_parameters():
        p.requires_grad = not train_head_only

    if train_head_only:
        for p in head.parameters():
            p.requires_grad = True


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
        print("Ultralytics v8.3+ does not support streaming metrics via model.train(..., stream=True). Logs will be printed by the trainer.")
    return model.train(data=str(data_yaml), epochs=epochs, lr0=lr0, device=device_arg, **kwargs)


# -----------------------------
# Strategy A: soft-alignment callback (Top-4 keep, rest kept with prob p)
# -----------------------------
@torch.no_grad()
def _severity_gt_area_xywhn(b_xywhn: torch.Tensor) -> torch.Tensor:
    """Default GT severity proxy = bbox area in normalized xywh."""
    return (b_xywhn[:, 2] * b_xywhn[:, 3]).float()


def soft_keep_topk_gt_by_severity(trainer, k: int = 4, rest_keep_prob: float = 0.25, rng: Optional[torch.Generator] = None):
    """
    Modify trainer.batch in-place:
      - For each image, always keep Top-k GT by severity proxy (area).
      - For the remaining GT of that image, keep each with probability p (rest_keep_prob).
    This implements an expected down-weighting for non-Top-k targets without changing the loss code.
    """
    batch = trainer.batch
    if not {"batch_idx", "bboxes", "cls"}.issubset(batch.keys()):
        return  # Unexpected batch format

    bi: torch.Tensor = batch["batch_idx"]            # (N,)
    b: torch.Tensor = batch["bboxes"]                # (N,4) xywhn
    cls: torch.Tensor = batch["cls"]
    if cls.ndim > 1:
        cls = cls.squeeze(-1)

    keep_indices = []
    unique_imgs = bi.unique()
    if rng is None:
        rng = torch.Generator(device=b.device)
        # it's okay to not set a fixed seed here; if needed, user can set torch.manual_seed outside.

    for img_idx in unique_imgs:
        idx = torch.where(bi == img_idx)[0]
        if idx.numel() <= k:
            keep_indices.append(idx)
            continue

        scores = _severity_gt_area_xywhn(b[idx])
        # Top-k
        topk_local = torch.topk(scores, k).indices
        keep_topk = idx[topk_local]

        # Rest: Bernoulli(p)
        rest = torch.tensor([i for i in idx.tolist() if i not in keep_topk.tolist()], device=idx.device)
        if rest.numel() > 0:
            bern = torch.rand(rest.shape[0], generator=rng, device=rest.device)
            rest_keep_mask = (bern < rest_keep_prob)
            if rest_keep_mask.any():
                keep_rest = rest[rest_keep_mask]
                keep_indices.append(torch.cat([keep_topk, keep_rest], dim=0))
            else:
                keep_indices.append(keep_topk)
        else:
            keep_indices.append(keep_topk)

    keep = torch.cat(keep_indices) if keep_indices else torch.arange(len(b), device=b.device)

    # Apply selection
    for key in ("batch_idx", "bboxes", "cls"):
        batch[key] = batch[key][keep]
    trainer.batch = batch


def make_soft_alignment_callback(k: int = 4, rest_keep_prob: float = 0.25):
    """Ultralytics callback dict for Strategy A."""
    return {"on_preprocess_batch_end": lambda t: soft_keep_topk_gt_by_severity(t, k=k, rest_keep_prob=rest_keep_prob)}


# --------- helpers for Detect head internals ----------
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
# ---- 放在 yolo_transfer.py 里，与 soft_keep_topk_gt_by_severity 同级 ----

def register_soft_alignment(model, k: int = 4, rest_keep_prob: float = 0.25):
    """
    Register Strategy-A soft-alignment callback on a YOLO model.
    Use Ultralytics' model.add_callback API instead of passing callbacks to train().
    """
    # 先移除同名回调以避免重复（可选，取决于你的版本；没有 delete_callback 也没关系）
    # Ultralytics 里 callbacks 是 defaultdict(list)，我们手动去重更稳妥：
    existing = []
    for f in model.callbacks.get("on_preprocess_batch_end", []):
        existing.append(f)
    # 简单去重：如果已有我们同签名函数，就不重复加
    for f in existing:
        if getattr(f, "__name__", "") == "soft_keep_topk_gt_by_severity":
            # 已经加过则直接返回
            return

    # 通过闭包把参数固化
    def _wrapped(trainer):
        return soft_keep_topk_gt_by_severity(trainer, k=k, rest_keep_prob=rest_keep_prob)

    model.add_callback("on_preprocess_batch_end", _wrapped)
