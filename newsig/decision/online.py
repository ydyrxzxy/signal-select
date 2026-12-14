"""在线 ACI 漂移闭环（设计 §11.4）。

* AdaptiveConformal：online 调整 gamma，使预测集误覆盖率逼近 alpha
  （gamma_{t+1} = gamma_t + eta * (err_t - alpha)，裁剪到 [0, gamma_max]）。
  判定时把 gamma 映射成 q_hat 的乘性放宽系数 q_multiplier = 1 + gamma（保守方向）。
* OnlineACI：把 gamma 与更新计数持久化到 JSON，配合带真值反馈的行形成闭环：
  - 判定：pipeline.analyze(..., aci=online) 自动使用 q_multiplier；
  - 反馈：online.observe(result, truth) 或 online.observe_report(rows) 更新 gamma；
  - 状态：每次 update 原子写回 JSON，进程重启后可继续。

注意：闭环只放宽不收紧（gamma >= 0），不会突破设计要求的覆盖下限；
`eval.drift.weekly_report` 复用同一套 AdaptiveConformal 实现。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..utils import atomic_write_text, load_json

UNSEEN_TRUTH = ("unseen", "chirp", "ppm_burst", "gfsk_hop")


class AdaptiveConformal:
    """ACI：gamma_{t+1} = gamma_t + eta * (err_t - alpha)，裁剪到 [0, gamma_max]。"""

    def __init__(self, alpha: float = 0.05, eta: float = 0.02, gamma_max: float = 0.5):
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.gamma_max = float(gamma_max)
        self.gamma = 0.0
        self.history: list[dict] = []

    def update(self, covered: bool) -> float:
        err = 0.0 if covered else 1.0
        self.gamma = float(min(self.gamma_max, max(0.0, self.gamma + self.eta * (err - self.alpha))))
        self.history.append({"covered": bool(covered), "gamma": self.gamma})
        return self.gamma

    @property
    def q_multiplier(self) -> float:
        """把 gamma 映射成 q_hat 的乘性放宽系数（>1 更保守）。"""
        return 1.0 + self.gamma


def is_covered(result: dict, truth: str | None) -> bool:
    """判断一次判定的共形覆盖是否成立（兼容离线评测行与 analyze 输出）。

    * 有 prediction_set 且有 truth：truth ∈ prediction_set；
      未见类真值（truth 不在已知类中）视为覆盖当且仅当未判为高价值（正确拒判）；
    * 否则回退：判定原因不是 undetermined / evidence_insufficient 即视为覆盖。
    """
    if truth is None:
        return not str(result.get("reason", "")).startswith(("undetermined", "evidence_insufficient"))
    pset = result.get("prediction_set")
    if pset is not None:
        if truth in pset:
            return True
        if truth in UNSEEN_TRUTH and not result.get("is_high_value"):
            return True
        return False
    return not str(result.get("reason", "")).startswith(("undetermined", "evidence_insufficient"))


class OnlineACI:
    """带持久化状态的在线 ACI 闭环。"""

    def __init__(self, state_path: str | Path | None = None, *, alpha: float = 0.05,
                 eta: float = 0.02, gamma_max: float = 0.5):
        self.state_path = Path(state_path) if state_path is not None else None
        self.aci = AdaptiveConformal(alpha=alpha, eta=eta, gamma_max=gamma_max)
        self.n_updates = 0
        self.n_covered = 0
        self.updated_at = ""
        if self.state_path is not None and self.state_path.exists():
            self.load()

    # ------------------------------------------------------------------ 状态
    def load(self) -> dict:
        if self.state_path is None or not self.state_path.exists():
            return self.to_dict()
        d = load_json(self.state_path)
        a = self.aci
        a.alpha = float(d.get("alpha", a.alpha))
        a.eta = float(d.get("eta", a.eta))
        a.gamma_max = float(d.get("gamma_max", a.gamma_max))
        a.gamma = float(d.get("gamma", 0.0))
        self.n_updates = int(d.get("n_updates", 0))
        self.n_covered = int(d.get("n_covered", 0))
        self.updated_at = str(d.get("updated_at", ""))
        return self.to_dict()

    def save(self) -> None:
        if self.state_path is None:
            return
        self.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_text(self.state_path, json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    def to_dict(self) -> dict:
        a = self.aci
        rate = (self.n_covered / self.n_updates) if self.n_updates else None
        return {"state_path": str(self.state_path) if self.state_path else None,
                "alpha": a.alpha, "eta": a.eta, "gamma_max": a.gamma_max,
                "gamma": round(a.gamma, 6), "q_multiplier": round(a.q_multiplier, 6),
                "n_updates": self.n_updates, "n_covered": self.n_covered,
                "empirical_coverage": None if rate is None else round(rate, 4),
                "updated_at": self.updated_at}

    @property
    def q_multiplier(self) -> float:
        return self.aci.q_multiplier

    # ------------------------------------------------------------------ 闭环
    def update(self, covered: bool, *, save: bool = True) -> float:
        g = self.aci.update(bool(covered))
        self.n_updates += 1
        self.n_covered += int(bool(covered))
        if save:
            self.save()
        return g

    def observe(self, result: dict, truth: str | None) -> bool | None:
        """给定判定结果与真值，更新 ACI（truth 为 None 时不更新）。"""
        if truth is None:
            return None
        covered = is_covered(result, truth)
        self.update(covered)
        return covered

    def observe_report(self, rows: list[dict], *, save: bool = True) -> dict:
        """从评测报告行（含 truth）回放反馈，更新 ACI 状态。"""
        n = 0
        for r in rows:
            truth = r.get("truth")
            if truth is None:
                continue
            covered = is_covered(r, truth)
            self.aci.update(covered)
            self.n_updates += 1
            self.n_covered += int(bool(covered))
            n += 1
        if save:
            self.save()
        return {"n_observed": n, **self.to_dict()}


def load_online(state_path: str | Path | None = None, **kw) -> OnlineACI:
    """构造并加载 OnlineACI 状态（文件不存在时从默认参数开始）。"""
    return OnlineACI(state_path, **kw)
