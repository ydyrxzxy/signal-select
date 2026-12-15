"""工程配置：路径常量与默认超参数（全部相对本仓库根目录，不写死用户路径）。"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _base_root() -> Path:
    """仓库根目录；PyInstaller 冻结打包后指向解包目录（sys._MEIPASS）。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


ROOT = _base_root()
ARTIFACTS = Path(os.environ.get("NEWSIG_ARTIFACTS", ROOT / "newsig" / "artifacts"))
REPORTS = Path(os.environ.get("NEWSIG_REPORTS", ROOT / "reports"))

# 只读外部数据（默认位置；可用环境变量 NEWSIG_MENSAD_DATA 或 CLI 参数覆盖）
MENSAD_DATA = Path(os.environ.get("NEWSIG_MENSAD_DATA", r"D:\MenSAD\_data\civil\MenSAD\数据"))
MENSAD_DEV = MENSAD_DATA / "开发与测试"
MENSAD_UNSEEN = MENSAD_DATA / "仅开集测试"


@dataclass
class TrainConfig:
    """合成特征训练集与族模型训练默认值。"""

    data_path: Path = ARTIFACTS / "train_v2.npz"
    out_dir: Path = ARTIFACTS
    n_per_scale: float = 1.0
    snrs: tuple[float, ...] = (0.0, -5.0, -10.0, -15.0)
    seed: int = 20261214
    workers: int = 12


@dataclass
class NeuralConfig:
    """双路神经主干（设计 §5.1/§5.3）的默认训练超参。"""

    epochs: int = 8
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    supcon_weight: float = 0.3
    reg_weight: float = 0.2
    label_smoothing: float = 0.05
    temperature: float = 0.1
    arcface_margin: float = 0.0
    seed: int = 7
    spec_shape: tuple[int, int] = (96, 96)
    lag_bins: int = 64


@dataclass
class DetectorConfig:
    """学习式时空频检测器（设计 §4）的默认超参。"""

    epochs: int = 200
    batch_size: int = 16
    lr: float = 1e-3
    n_train: int = 1600
    n_val: int = 400
    n_test: int = 400
    workers: int = 12
    seed: int = 11
    # 谱图形状 (n_freq, n_time)：频率轴 192 像素使窄带框高度翻倍（IoU@0.5 更容易命中）
    img_shape: tuple[int, int] = (192, 96)
    data_path: Path = ARTIFACTS / "detector_v4.npz"
    stride: int = 4
    score_thr: float = 0.3
    iou_thr: float = 0.5


@dataclass
class EvalConfig:
    """评测/校准默认值。"""

    workers: int = 12
    alpha: float = 0.05
    z: float = 1.96
    extra: dict = field(default_factory=dict)
