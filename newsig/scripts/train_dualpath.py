"""训练双路神经表征模型（DualPathNet）→ artifacts/dualpath_v1.pt。

* 输入：repr_v1.npz（spec (N,96,96) float16、lag (N,64) float32、y、snr、seed、cp_frac、bw_hz、scs_hz）。
* 训练/验证按 seed%5 划分（不随机打乱，可复现）。
* 损失：对称交叉熵 + 0.3·SupCon + 0.2·参数回归 L1（log10 空间）。
* 用法：python -m newsig.scripts.train_dualpath --data newsig/artifacts/repr_v1.npz --epochs 8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..models import dualpath as dp
from ..models.family import CLASSES

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _targets(npz, idx, train: bool) -> torch.Tensor:
    cp = np.clip(np.asarray(npz["cp_frac"][idx], np.float64), 0.0, 1.0)
    bw = np.log10(np.maximum(np.asarray(npz["bw_hz"][idx], np.float64), 1.0))
    scs = np.log10(np.maximum(np.asarray(npz["scs_hz"][idx], np.float64), 1.0))
    return torch.tensor(np.stack([cp, bw, scs], axis=1), dtype=torch.float32)


def train(data_path: str, out_dir: str | None = None, *, epochs: int = 8, lr: float = 1e-3,
          batch_size: int = 32, seed: int = 0, max_samples: int | None = None) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = np.load(data_path, allow_pickle=False)
    spec = np.asarray(d["spec"], np.float32)
    lag = np.asarray(d["lag"], np.float32)
    y = np.asarray(d["y"]).astype(str)
    seeds = np.asarray(d["seed"], np.int64)
    val_mask = (seeds % 5) == 0
    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)
    if max_samples:
        tr_idx = tr_idx[: int(max_samples)]
    classes = [c for c in CLASSES if c in set(y.tolist())]
    for c in sorted(set(y.tolist())):
        if c not in classes and c in CLASSES:
            classes.append(c)
    c2i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c2i.get(v, -1) for v in y], np.int64)
    known_tr = tr_idx[y_idx[tr_idx] >= 0]
    known_va = va_idx[y_idx[va_idx] >= 0]

    model = dp.DualPathNet(n_classes=len(classes), spec_shape=tuple(spec.shape[1:]),
                           lag_bins=int(lag.shape[1]), emb_dim=128)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    history = []
    # 目标参数统计（只用训练集）
    tgt = _targets(d, tr_idx, True)
    mu, sd = tgt.mean(0), tgt.std(0).clamp_min(1e-6)
    for ep in range(int(epochs)):
        model.train()
        perm = np.random.permutation(len(known_tr))
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            ids = known_tr[perm[i:i + batch_size]]
            if len(ids) < 2:
                continue
            xs = torch.from_numpy(spec[ids][:, None])
            xl = torch.from_numpy(lag[ids][:, None])
            yy = torch.from_numpy(y_idx[ids])
            out = model(xs, xl)
            logits = dp.arcface_logits(out["embed_norm"], yy, model.arc_weight, margin=0.1, scale=30.0)
            loss = dp.symmetric_ce_loss(logits, yy, label_smoothing=0.05, rce_weight=0.1)
            loss = loss + 0.3 * dp.supcon_loss(out["embed_norm"], yy)
            tt = _targets(d, ids, True)
            loss = loss + 0.2 * (torch.abs((out["params"] - mu) / sd - (tt - mu) / sd)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(ids)
            n += len(ids)
        # 验证
        model.eval()
        with torch.no_grad():
            if len(known_va):
                outv = model(torch.from_numpy(spec[known_va][:, None]), torch.from_numpy(lag[known_va][:, None]))
                predv = outv["logits"].argmax(1).numpy()
                vacc = float(np.mean(predv == y_idx[known_va]))
            else:
                vacc = None
        history.append({"epoch": ep + 1, "loss": round(tot / max(n, 1), 4), "val_acc": vacc})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    out = Path(out_dir) if out_dir else ARTIFACTS
    out.mkdir(parents=True, exist_ok=True)
    meta = {"classes": classes, "epochs": epochs, "val_acc": history[-1]["val_acc"],
            "history": history, "param_mu": mu.tolist(), "param_sd": sd.tolist(),
            "data": str(data_path)}
    path = dp.save_dualpath(model, out / "dualpath_v1.pt", classes=classes, meta=meta)
    (out / "dualpath_train_stats.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"path": path, "classes": classes, "val_acc": history[-1]["val_acc"],
            "final_loss": history[-1]["loss"], "elapsed_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ARTIFACTS / "repr_v1.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.out, epochs=a.epochs, lr=a.lr, batch_size=a.batch,
                           seed=a.seed, max_samples=a.max_samples), ensure_ascii=False, indent=1))
