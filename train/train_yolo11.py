import argparse
import os
import sys
import json
import yaml
import math
import random
import shutil
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from ultralytics import YOLO


# =========================
# 参数解析
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO11 训练脚本（集装箱检测/损伤识别）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 必需
    parser.add_argument("--data", type=str, required=True, help="数据集配置文件路径 (data.yaml)")

    # 模型/权重
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="模型（.pt 预训练 或 .yaml 结构定义），用于从头/预训练开始"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="已有权重（.pt），用于微调/恢复"
    )

    # 训练基本参数
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch", type=int, default=16, help="批量大小")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像边长")
    parser.add_argument("--device", type=str, default="", help="设备，如 '0' 或 '0,1' 或 'cpu'；留空自动选择")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader 线程数")
    parser.add_argument("--resume", action="store_true", help="从上次中断的 last.pt 恢复训练")

    # 优化器/学习率
    parser.add_argument("--optimizer", type=str, default="auto",
                        choices=["SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"], help="优化器")
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率")
    parser.add_argument("--lrf", type=float, default=0.01, help="最终学习率倍率（lr0*lrf）")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD 动量/Adam beta1")
    parser.add_argument("--weight_decay", type=float, default=0.0005, help="权重衰减")
    parser.add_argument("--cos_lr", action="store_true", help="使用余弦学习率调度")

    # 数据增强（Ultralytics 原生）
    parser.add_argument("--hsv_h", type=float, default=0.015, help="HSV Hue")
    parser.add_argument("--hsv_s", type=float, default=0.7, help="HSV Saturation")
    parser.add_argument("--hsv_v", type=float, default=0.4, help="HSV Value")
    parser.add_argument("--degrees", type=float, default=0.0, help="旋转（±度）")
    parser.add_argument("--translate", type=float, default=0.1, help="平移（比例）")
    parser.add_argument("--scale", type=float, default=0.5, help="缩放（增益）")
    parser.add_argument("--shear", type=float, default=0.0, help="剪切（±度）")
    parser.add_argument("--perspective", type=float, default=0.0, help="透视变换（比例）")
    parser.add_argument("--flipud", type=float, default=0.0, help="上下翻转概率")
    parser.add_argument("--fliplr", type=float, default=0.5, help="左右翻转概率")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic 概率")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp 概率")
    parser.add_argument("--copy_paste", type=float, default=0.0, help="Copy-Paste 概率")
    parser.add_argument("--close_mosaic", type=int, default=10, help="最后 n 个 epoch 关闭 Mosaic")

    # 训练管理
    parser.add_argument("--project", type=str, default="runs/detect", help="项目目录")
    parser.add_argument("--name", type=str, default="train", help="实验名")
    parser.add_argument("--exist_ok", action="store_true", help="允许覆盖同名实验目录")
    parser.add_argument("--save", action="store_true", default=True, help="保存检查点")
    parser.add_argument("--save_period", type=int, default=-1, help="每隔 n 轮保存（-1 禁用）")
    parser.add_argument("--patience", type=int, default=50, help="早停耐心（epoch）")
    parser.add_argument("--cache", type=str, default="False", choices=["True", "False", "ram", "disk"], help="缓存策略")
    parser.add_argument("--amp", action="store_true", default=True, help="自动混合精度 AMP")
    parser.add_argument("--val", action="store_true", default=True, help="训练期间进行验证")
    parser.add_argument("--plots", action="store_true", default=True, help="保存训练/验证可视化图")
    parser.add_argument("--rect", action="store_true", help="矩形训练")
    parser.add_argument("--single_cls", action="store_true", help="将多类视为单类训练")
    parser.add_argument("--freeze", type=int, default=None, help="冻结前 n 层（迁移学习稳定前期）")

    # 可重复性
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--deterministic", action="store_true", help="确定性训练（可能稍降速）")

    # 新增save_path参数，直接指定保存目录
    parser.add_argument("--save_path", type=str, default="", help="模型和结果保存路径，若指定则覆盖project/name")

    return parser.parse_args()


# =========================
# 工具函数
# =========================
def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # 牺牲速度换稳定复现
    else:
        torch.backends.cudnn.benchmark = True


def resolve_path(p: str) -> Path:
    p = Path(p)
    if not p.is_absolute():
        p = (Path(__file__).parent / p).resolve()
    return p


def parse_cache_arg(s: str):
    # Ultralytics 接受 True/False 或 'ram'/'disk'
    if s == "True":
        return True
    if s == "False":
        return False
    return s  # 'ram' or 'disk'


def show_devices_and_choose(device_arg: str) -> str:
    if device_arg:
        return device_arg  # 用户显式指定
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print(f"检测到 {n} 个可用 GPU：")
        for i in range(n):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        return ",".join(str(i) for i in range(n)) if n > 1 else "0"
    print("未检测到 GPU，使用 CPU。")
    return "cpu"


def validate_data_yaml(data_yaml_path: Path):
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"数据集配置文件不存在：{data_yaml_path}")
    if data_yaml_path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"数据集配置文件必须是 .yaml/.yml：{data_yaml_path}")

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    missing = []
    for k in ["train", "val"]:
        if k not in cfg:
            missing.append(k)
    if missing:
        raise ValueError(f"data.yaml 缺少字段：{missing}（至少需包含 train/val）")

    # 粗略校验路径是否存在（支持列表/字符串）
    def _exists(x):
        if isinstance(x, (list, tuple)):
            return all(Path(str(p)).exists() for p in x)
        return Path(str(x)).exists()

    warn_any = False
    for split in ["train", "val", "test"]:
        if split in cfg:
            if not _exists(cfg[split]):
                print(f"[警告] data.yaml 中的 {split} 路径不存在：{cfg[split]}")
                warn_any = True
    if warn_any:
        print("提示：若使用相对路径，请确认基于 data.yaml 所在目录。Ultralytics 会相对 data.yaml 解析路径。")

    return cfg


def auto_find_last_checkpoint(project: str, name: str) -> Path:
    candidate = Path(project) / name / "weights" / "last.pt"
    return candidate if candidate.exists() else Path("")


def build_model(args) -> YOLO:
    # resume 优先（若没提供 --weights）
    if args.resume and not args.weights:
        last = auto_find_last_checkpoint(args.project, args.name)
        if last:
            print(f"从上次检查点恢复（--resume）：{last}")
            return YOLO(str(last))
        else:
            print("未找到 last.pt，忽略 --resume。")

    # 明确提供了 --weights：加载该权重
    if args.weights:
        w = resolve_path(args.weights)
        if not w.exists():
            raise FileNotFoundError(f"指定权重不存在：{w}")
        print(f"加载自定义权重：{w}")
        return YOLO(str(w))

    # 否则依据 --model 选择：.pt 预训练 或 .yaml 结构
    m = args.model
    if m.endswith(".pt"):
        print(f"加载预训练模型：{m}")
        return YOLO(m)
    elif m.endswith(".yaml") or m.endswith(".yml"):
        mpath = resolve_path(m)
        if not mpath.exists():
            raise FileNotFoundError(f"模型结构文件不存在：{mpath}")
        print(f"从结构定义创建模型：{mpath}")
        return YOLO(str(mpath))
    else:
        raise ValueError(f"--model 仅接受 .pt 或 .yaml：收到 {m}")


def filtered_train_args(args, data_path_str: str, device_str: str):
    """
    仅保留 Ultralytics YOLO v8/11 常用且稳定的 train() 参数，避免未知参数导致的问题。
    """
    # 如果直接指定save_path，则覆盖project/name
    use_save_path = getattr(args, "save_path", None)
    if use_save_path and use_save_path.strip():
        project_root = Path(args.save_path).expanduser().resolve()
        project = str(project_root.parent)
        name = project_root.name
    else:
        project = args.project
        name = args.name

    params = dict(
        data=data_path_str,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device_str,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        close_mosaic=args.close_mosaic,
        project=project,
        name=name,
        exist_ok=args.exist_ok,
        patience=args.patience,
        save=args.save,
        save_period=args.save_period,
        cache=parse_cache_arg(args.cache),
        amp=args.amp,
        val=args.val,
        plots=args.plots,
        rect=args.rect,
        single_cls=args.single_cls,
        cos_lr=args.cos_lr,
        seed=args.seed,
    )
    if args.freeze is not None:
        params["freeze"] = args.freeze
    return params


def pretty_print_config(d: dict, title="训练配置"):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    for k in sorted(d.keys()):
        print(f"{k:>18s}: {d[k]}")
    print("=" * 60 + "\n")


def save_args_snapshot(save_dir: Path, args_dict: dict):
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / "args_used.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(args_dict, f, allow_unicode=True, sort_keys=True)
    except Exception as e:
        print(f"[警告] 保存 args_used.yaml 失败：{e}")


# =========================
# 主训练流程
# =========================
def main():
    args = parse_args()

    # 随机性控制
    set_seed(args.seed, args.deterministic)

    # 校验 data.yaml
    data_path = resolve_path(args.data)
    data_cfg = validate_data_yaml(data_path)

    # 设备选择
    device = show_devices_and_choose(args.device)

    # 构建/加载模型
    model = build_model(args)

    # 组装训练参数（仅保留官方稳定字段）
    train_kwargs = filtered_train_args(args, str(data_path), device)

    # 友好展示配置
    pretty_print_config(train_kwargs, "训练配置（已过滤，仅传入 Ultralytics 支持字段）")

    # 开始训练
    print("开始训练……\n")
    try:
        results = model.train(**train_kwargs)
    except KeyboardInterrupt:
        print("\n训练被用户中断。")
        sys.exit(130)
    except Exception as e:
        print(f"\n训练过程中发生错误：{e}")
        raise

    # save_path优先，否则project/name
    if hasattr(args, "save_path") and args.save_path and args.save_path.strip():
        save_dir = Path(args.save_path).expanduser().resolve()
    else:
        # 结果路径（优先从 trainer 获取，回退到 project/name）
        save_dir = None
        try:
            save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", ""))  # 可能存在
        except Exception:
            save_dir = None
        if not save_dir:
            save_dir = Path(args.project) / args.name

    # 保存一次参数快照，便于复现
    save_args_snapshot(save_dir, {
        "cmdline": sys.argv,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_kwargs": train_kwargs
    })

    # 汇报
    print("\n" + "=" * 60)
    print("训练完成 ✅")
    print("=" * 60)
    print(f"权重目录：{save_dir / 'weights'}")
    print(f"  - 最佳权重：{save_dir / 'weights' / 'best.pt'}")
    print(f"  - 最后权重：{save_dir / 'weights' / 'last.pt'}")
    if args.plots:
        print(f"可视化图：{save_dir / 'results.png'}")
        print(f"混淆矩阵：{save_dir / 'confusion_matrix.png'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
