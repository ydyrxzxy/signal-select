"""双路神经主干（设计 §5.1）：2D 谱图 CNN + 1D CP lag 剖面 CNN → 融合嵌入。

* 损失：SupCon（嵌入空间对比）+ ArcFace（可选角度间隔）+ 对称交叉熵（含 RCE 项）。
* 预测头：族分类头 + 参数回归头（cp_frac, log10(bw_hz), log10(scs_hz+1)）。
* 仅在安装 torch 时可用；`newsig.models.__init__` 不导入本模块，避免无 torch 环境失败。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DualPathNet", "supcon_loss", "symmetric_ce_loss", "arcface_logits",
           "predict_proba", "save_dualpath", "load_dualpath"]


class DualPathNet(nn.Module):
    def __init__(self, n_classes: int = 8, spec_shape: tuple[int, int] = (96, 96),
                 lag_bins: int = 64, emb_dim: int = 128):
        super().__init__()
        self.n_classes = int(n_classes)
        self.spec_shape = tuple(spec_shape)
        self.lag_bins = int(lag_bins)
        self.emb_dim = int(emb_dim)
        self.spec_enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.spec_fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, emb_dim), nn.ReLU(inplace=True))
        self.lag_enc = nn.Sequential(
            nn.Conv1d(1, 32, 3, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.lag_fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, emb_dim), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim), nn.ReLU(inplace=True))
        self.family_head = nn.Linear(emb_dim, n_classes)
        self.param_head = nn.Linear(emb_dim, 3)
        self.arc_weight = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.05)

    def forward(self, spec: torch.Tensor, lag: torch.Tensor) -> dict:
        if spec.ndim == 3:
            spec = spec.unsqueeze(1)
        if lag.ndim == 2:
            lag = lag.unsqueeze(1)
        z_s = self.spec_fc(self.spec_enc(spec))
        z_l = self.lag_fc(self.lag_enc(lag))
        emb = self.fuse(torch.cat([z_s, z_l], dim=1))
        emb_norm = F.normalize(emb, dim=1)
        # 推理/验证用余弦分类器（与训练 ArcFace 同一权重，margin=0）
        logits = arcface_logits(emb_norm, None, self.arc_weight, margin=0.0, scale=30.0)
        params = self.param_head(emb)
        return {"logits": logits, "embed": emb, "embed_norm": emb_norm,
                "params": params}


# ---------------------------------------------------------------- 损失
def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive Loss（Khosla et al. 2020）。"""
    z = F.normalize(features, dim=1)
    n = z.size(0)
    if n <= 1:
        return z.sum() * 0.0
    sim = (z @ z.t()) / max(float(temperature), 1e-6)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    # 用大负数而非 -inf，避免后面 log_prob * 0 产生 NaN（-inf*0）
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    pos_count = pos.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return z.sum() * 0.0
    loss_i = -(log_prob * pos.to(log_prob.dtype)).sum(dim=1)[valid] / pos_count[valid]
    return loss_i.mean()


def symmetric_ce_loss(logits: torch.Tensor, labels: torch.Tensor, *,
                      label_smoothing: float = 0.05, rce_weight: float = 0.1,
                      n_classes: int | None = None) -> torch.Tensor:
    """对称交叉熵：平滑标签 CE + RCE（-Σ p·log q_smooth），对噪声标签更稳健。"""
    nc = int(logits.size(1) if n_classes is None else n_classes)
    eps = float(label_smoothing)
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    q = torch.full_like(logp, eps / max(nc - 1, 1))
    q.scatter_(1, labels.unsqueeze(1), 1.0 - eps)
    ce = -(q * logp).sum(dim=1).mean()
    rce = -(p * torch.log(q.clamp_min(1e-9))).sum(dim=1).mean()
    return ce + float(rce_weight) * rce


def arcface_logits(features: torch.Tensor, labels: torch.Tensor | None,
                   weight: torch.Tensor, *, margin: float = 0.1, scale: float = 30.0) -> torch.Tensor:
    """ArcFace 角度间隔 logits；margin<=0 退化为余弦分类器。"""
    cos = F.linear(F.normalize(features, dim=1), F.normalize(weight, dim=1)).clamp(-1 + 1e-6, 1 - 1e-6)
    if margin > 0 and labels is not None:
        theta = torch.acos(cos)
        target = torch.cos(theta + margin)
        onehot = F.one_hot(labels, cos.size(1)).bool()
        cos = torch.where(onehot, target, cos)
    return cos * float(scale)


# ---------------------------------------------------------------- 推理与存取
@torch.no_grad()
def predict_proba(model: DualPathNet, spec: torch.Tensor, lag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    out = model(spec, lag)
    return F.softmax(out["logits"], dim=1), out["embed_norm"]


def save_dualpath(model: DualPathNet, path, *, classes: list[str], meta: dict | None = None) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "classes": list(classes),
               "config": {"n_classes": model.n_classes, "spec_shape": list(model.spec_shape),
                          "lag_bins": model.lag_bins, "emb_dim": model.emb_dim},
               "meta": meta or {}}
    torch.save(payload, p)
    return str(p)


def load_dualpath(path) -> tuple[DualPathNet, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = DualPathNet(n_classes=cfg["n_classes"], spec_shape=tuple(cfg["spec_shape"]),
                        lag_bins=cfg["lag_bins"], emb_dim=cfg["emb_dim"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, {"classes": payload.get("classes", []), "meta": payload.get("meta", {})}
