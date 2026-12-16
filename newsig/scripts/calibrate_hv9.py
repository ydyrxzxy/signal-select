"""hv9 验证集重标：温度缩放（temperature） + 阈值（t_hv / t_low / t_noise），带角色护栏。

用途：当带标签验证数据到位后，在**验证集**上最小化 NLL 拟合概率温度 T，再在阈值
网格上重选 ``t_hv`` / ``t_low`` / ``t_noise``，输出 before/after 对比与可选的
``hv9_policy_recal.json`` / ``hv9_temperature.json``。**全程 in-sample**：所有数字
都是拟合/选择所在验证集上的数字，必须在新数据（独立验证集或锁定的 test 集）上
复验后，才允许替换生产 policy。

角色护栏：

* ``--role validation``（默认，正式口径）：唯一允许用于温度/阈值重标的角色；
* ``--role test``：**直接拒绝**（退出码 2）——test 集锁定，只评不调；
* ``--role development``：允许但报告写入显著警告（开发集 in-sample 参考，不得作
  认证结论）。

小样本护栏：``n_hv < 30`` 或 ``n_ordinary < 30`` 时默认拒绝（退出码 2，stderr
提示 ``--force``）；``--force`` 才继续，并在报告与 warnings 中标注「样本不足、
阈值不可靠、仅 in-sample 参考」。

流程（全部基于所选验证数据）：

1. 取模型/基线策略：``load_hv9_defaults(model_path=..., policy_path=...)``（可用
   ``--model`` / ``--policy`` 覆盖；测试可注入 ``analyzer=``）；
2. 每条数据：``extract_hv9`` → ``vector`` → 模型 ``proba`` → 未缩放原始概率；
   基线策略下 ``decide`` 得 before 指标（``hv9.metrics.summarize``）；
3. 温度拟合：``T ∈ np.round(np.linspace(0.6, 1.6, 21), 2)``，最小化
   ``p^(1/T)`` 归一化后正确类概率的负对数均值（NLL）；平局选更接近 1.0；
4. 用 ``T`` 缩放后的概率（与 ``HV9Analyzer.raw_probs`` 同式：``p^(1/T)`` 归一化）
   重跑 ``decide``，在阈值网格上选优：
   优先验收项通过数（``metrics`` 的 checks），其次综合分
   ``pd_10_15 + 0.4*pd_0_5 + 0.5*type_acc - 3*false_accept``，再次贴近基线阈值；
5. before/after 对比表（同一验证集，in-sample）；
6. 仅 ``--apply`` 才写 artifacts：``hv9_policy_recal.json``（不改
   ``hv9_policy.json``，保留 type_prior/protocol 等原值，version 加 ``-recal``）
   与 ``hv9_temperature.json``；不 ``--apply`` 只写 ``reports/recal_<name>.json/.md``。

用法::

    python -m newsig.scripts.calibrate_hv9 --src data/val --role validation
    python -m newsig.scripts.calibrate_hv9 --src data/val --role validation --apply
    # 退出码：0 成功；2 输入/角色/样本护栏/读取/接口错误

模块导出纯函数：:func:`nll_of`、:func:`fit_temperature`、:func:`tune_policy`，
以及 :func:`run`、:func:`main`。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from newsig import config
from newsig.features import hv9 as hv9_feat
from newsig.hv9 import analyzer as hv9_analyzer
from newsig.hv9 import metrics as hv9_metrics
from newsig.hv9 import sigmf
from newsig.scripts import eval_hv9_external as ext
from newsig.taxonomy import HV9_ALL_CLASSES, HV9_HV_CLASSES

PROFILES: tuple[str, ...] = ("civil", "hv9", "hv9_proto")
DEFAULT_PROFILE = "hv9"
ROLES: tuple[str, ...] = ("validation", "test", "development")
DEFAULT_ROLE = "validation"

#: 温度拟合网格（与任务口径一致：0.60 ~ 1.60，步长 0.05，含 1.0）
TEMP_GRID: list[float] = [round(float(v), 2) for v in np.linspace(0.6, 1.6, 21)]
#: 阈值网格
T_HV_GRID: list[float] = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
T_LOW_GRID: list[float] = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
T_NOISE_GRID: list[float] = [0.55, 0.60, 0.65, 0.70]
#: 小样本护栏（HV / ordinary 各自最少样本数）
MIN_HV = 30
MIN_ORDINARY = 30

_HV_SET = set(HV9_HV_CLASSES)
_MEASURED_KEYS: tuple[str, ...] = ("pd_0_5db", "pd_10_15db", "false_accept", "type_acc", "undetermined")
_MEASURED_NAMES: dict[str, str] = {
    "pd_0_5db": "Pd@0/−5 dB",
    "pd_10_15db": "Pd@−10/−15 dB",
    "false_accept": "普通类误收率",
    "type_acc": "型号正确率",
    "undetermined": "无法判定率",
}
_GRID_KEYS: tuple[str, ...] = ("t_hv", "t_low", "t_noise")

ROLE_DESCRIPTIONS: dict[str, str] = {
    "validation": "验证集（正式重标口径：可调参参考）",
    "test": "测试集（锁定，只评不调；重标直接拒绝）",
    "development": "开发集（in-sample 参考；数字不得作认证结论）",
}
ROLE_DECLARATIONS: dict[str, str] = {
    "validation": "验证集重标：温度与阈值均在本验证集上拟合/选择（in-sample），结果只供调参参考；必须在独立数据上复验后才可替换生产 policy。",
    "test": "测试集锁定：不得用于调参/重标（本脚本 --role test 直接拒绝）。",
    "development": "开发集：允许用于开发调试与 in-sample 参考；允许反复迭代，数字不代表泛化性能，不得作认证结论。",
}
ROLE_WARNINGS: dict[str, str | None] = {
    "validation": None,
    "test": None,  # test 直接拒绝，不会进入报告
    "development": "⚠ 开发集重标仅作 in-sample 参考：开发集数字不得作认证结论，重标结果必须在独立验证集/锁定 test 集上复验。",
}

APPLY_NOTE = (
    "仅在显式 --apply 时写入 artifacts：hv9_policy_recal.json（不改/不覆盖 hv9_policy.json）"
    "与 hv9_temperature.json；未 --apply 只写 reports/recal_<name>.json/.md。"
)
IN_SAMPLE_WARNING = (
    "本报告全部指标（before / after / 温度 NLL）均为所选验证数据上的 in-sample 数字："
    "温度与阈值正是用这批数据拟合/选出的，不得当作泛化性能或认证结论；"
    "重标阈值须在新数据（独立验证集或锁定 test 集）上复验。"
)

LIMITATIONS: list[str] = [
    "in-sample：温度与阈值均在所选验证数据上拟合/选择，before 与 after 都是 in-sample 数字；不得作为泛化性能或认证结论。",
    "角色护栏：test 集锁定，禁止用 test 调参（--role test 直接拒绝）；development 仅作开发集 in-sample 参考；正式重标使用独立 validation 集。",
    "重标阈值/温度必须在新数据（独立验证集或锁定 test 集）上复验（eval_hv9_external --role test，只评不调）；未复验前不得替换生产 policy。",
    "样本量：n_hv 或 n_ordinary < 30 时默认拒绝（--force 放行但结果不可靠）；即使 ≥30，小样本下网格搜索的阈值仍易过拟合，请结合 Wilson CI 与每族样本数解读。",
    "温度 T 的 NLL 拟合只使用 truth 位于模型 classes 中的样本（不在模型类别中的 ordinary/unseen 样本不参与拟合，仍参与 before/after 指标）；T 只校准置信度，不改变类别排序。",
    "阈值网格有限：选中结果仅是给定网格内最优；更细粒度或网格外的组合可能不同，且网格选优本身带来选择偏差。",
    "重标不重训模型、不改 type_prior / protocol / mask_feasible 等字段；若模型或特征维度更新，需重新运行本脚本。",
    "温度与阈值的判定在未裁剪的原始概率上先做温度缩放，再经 HV9Analyzer.decide 的规格可行集裁剪与规则判定，与 pipeline.analyze 的 hv9 路径同口径；若 analyzer.py 实现变化，请重新核对。",
    "若请求 profile=hv9_proto 但模型/策略为 canonical hv9（或反之），重标结果按基线策略实际 protocol 口径解读，并在报告 warnings 中告警。",
]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _pp(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:+.2f}"


def _esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(_esc(h) for h in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_esc("" if c is None else c) for c in row) + " |")
    return "\n".join(out)


def _verdict_of(result: dict) -> str:
    verdict = result.get("verdict")
    if verdict:
        return str(verdict)
    if result.get("is_high_value"):
        return "high_value"
    reason = str(result.get("reason", ""))
    if reason.startswith("no_signal"):
        return "no_signal"
    if reason.startswith("ordinary"):
        return "ordinary"
    if reason.startswith("evidence_insufficient"):
        return "evidence_insufficient"
    return "unknown"


# --------------------------------------------------------------------------- #
# 概率工具与纯函数：NLL / 温度拟合
# --------------------------------------------------------------------------- #
def _as_class_list(classes: Any, n_cols: int, *, where: str = "classes") -> list[str]:
    if classes is None:
        return [f"c{i}" for i in range(n_cols)]
    out = [str(c) for c in classes]
    if len(out) != n_cols:
        raise ValueError(f"{where} 数量（{len(out)}）与概率列数（{n_cols}）不一致")
    return out


def _coerce_probs_y(
    probs: Any,
    y: Any = None,
    classes: Any = None,
    *,
    where: str = "probs",
    auto_from_dict: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """把 ``probs`` / ``y`` / ``classes`` 归一化为 (P[n,C], y[n] 或 None, classes)。

    支持：``(n,C)`` 概率矩阵；``[{class: prob, ...}, ...]`` 字典列表（列顺序取
    ``classes``，缺省取首个字典的键序）；``y`` 可为整数下标或（给 ``classes`` 时）
    类别名字符串。字典列表且 ``auto_from_dict=True`` 时 ``y`` 可省略（取 argmax）。
    """
    is_dict_list = isinstance(probs, (list, tuple)) and len(probs) > 0 and isinstance(probs[0], dict)
    if is_dict_list:
        first = probs[0]
        cols = _as_class_list(classes if classes is not None else list(first.keys()), len(list(first.keys())))
        P = np.asarray([[float(d.get(c, 0.0)) for c in cols] for d in probs], dtype=float)
    else:
        P = np.asarray(probs, dtype=float)
        if P.ndim != 2:
            raise ValueError(f"{where} 需为二维 (n,C) 概率矩阵或 dict 列表，实际形状 {P.shape}")
        cols = _as_class_list(classes, P.shape[1])

    if P.shape[0] == 0 or P.shape[1] == 0:
        raise ValueError(f"{where} 为空（形状 {P.shape}）")
    if not np.all(np.isfinite(P)):
        raise ValueError(f"{where} 含 NaN/Inf")
    if np.any(P < 0):
        raise ValueError(f"{where} 含负值")

    n = P.shape[0]
    if y is None:
        if not (is_dict_list and auto_from_dict):
            raise ValueError(f"{where} 为数组时必须提供 y（每条的 correct-class 下标或类别名）")
        yy: np.ndarray | None = np.argmax(P, axis=1).astype(int)
    else:
        y_list = list(y)
        if len(y_list) != n:
            raise ValueError(f"y 长度（{len(y_list)}）与样本数（{n}）不一致")
        cmap = {c: i for i, c in enumerate(cols)}
        idx: list[int] = []
        for v in y_list:
            if isinstance(v, str):
                if v not in cmap:
                    raise ValueError(f"y 中的类别 {v!r} 不在 classes 中")
                idx.append(cmap[v])
            else:
                try:
                    iv = int(v)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"y 含非法下标 {v!r}") from exc
                idx.append(iv)
        yy = np.asarray(idx, dtype=int)
        if yy.min() < 0 or yy.max() >= P.shape[1]:
            raise ValueError(f"y 下标越界：范围 [{int(yy.min())}, {int(yy.max())}]，类别数 {P.shape[1]}")
    return P, yy, cols


def _tempered(probs: Any, T: float) -> np.ndarray:
    """温度缩放：``p^(1/T)`` 按行归一化（等价 softmax(log p / T)）。

    输入行和不为 1 时先按行归一化（容忍未归一化权重），再取幂；零概率保持为 0
    （下限 1e-12 仅用于数值稳定）。
    """
    P = np.asarray(probs, dtype=float)
    if P.ndim != 2:
        raise ValueError(f"probs 需为二维 (n,C)，实际形状 {P.shape}")
    if P.shape[0] == 0 or P.shape[1] == 0:
        raise ValueError("probs 为空")
    if not np.all(np.isfinite(P)):
        raise ValueError("probs 含 NaN/Inf")
    if np.any(P < 0):
        raise ValueError("probs 含负值")
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"温度 T 必须为正的有限数，实际：{T!r}")
    sums = P.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("probs 存在全零行，无法做温度缩放/计算 NLL")
    P = P / sums
    eps = 1e-12
    z = np.log(np.clip(P, eps, 1.0)) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_of(probs: Any, y: Any, T: float = 1.0, *, classes: Any = None) -> float:
    """温度 ``T`` 缩放后的负对数似然（NLL，自然对数）均值。

    ``p_T = softmax(log(p) / T)``（等价 ``p^(1/T)`` 归一化），
    ``NLL = -mean(log p_T[correct])``。NLL 越小越好。

    Parameters
    ----------
    probs:
        ``(n,C)`` 概率矩阵（或未归一化非负权重行），或 ``[{class: prob}, ...]``
        字典列表。
    y:
        每条样本的 correct-class：整数下标（0..C-1）或（给 ``classes`` 时）类别名。
    T:
        温度（> 0）；``T=1`` 即不缩放。
    classes:
        可选类别名列表（列顺序）；用于 y 为字符串时映射。

    Returns
    -------
    float
        平均 NLL（nats）；样本为空 / 形状不符 / 含非法值 / T 非正时抛 ValueError。
    """
    P, yy, _cols = _coerce_probs_y(probs, y, classes)
    assert yy is not None
    Z = _tempered(P, T)
    eps = 1e-12
    picked = Z[np.arange(len(yy)), yy]
    return float(-np.mean(np.log(np.clip(picked, eps, 1.0))))


def _default_temp_grid(grid: Sequence[float] | None) -> list[float]:
    if grid is None:
        return list(TEMP_GRID)
    vals: list[float] = []
    for v in grid:
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"温度网格含非数值：{v!r}") from exc
        if not np.isfinite(fv) or fv <= 0:
            raise ValueError(f"温度网格元素必须为正的有限数，实际：{v!r}")
        vals.append(fv)
    if not vals:
        raise ValueError("温度网格为空")
    return vals


def fit_temperature(
    probs: Any,
    y: Any = None,
    classes: Any = None,
    *,
    grid: Sequence[float] | None = None,
) -> tuple[float, dict]:
    """在温度网格上最小化 NLL，返回 ``(T*, 明细)``。

    ``T*`` 选择规则：NLL 最小；NLL 并列（差 < 1e-12）时选更接近 1.0 的温度
    （再按较小 T 稳定排序）。温度只缩放概率、不改变类别排序。NLL 用自然对数。

    Parameters
    ----------
    probs:
        ``(n,C)`` 概率矩阵，或 ``[{class: prob}, ...]`` 字典列表（此时 ``y`` 可省略，
        默认取每条 argmax 作为正确类；``classes`` 给出列顺序，缺省取首个字典键序）。
        数组输入时必须给 ``y``。
    y:
        correct-class：整数下标或（给 ``classes`` 时）类别名；字典列表可省略。
    classes:
        类别名（列顺序）。
    grid:
        温度网格；默认 :data:`TEMP_GRID`（0.60~1.60，步长 0.05）。

    Returns
    -------
    (T_star, detail)
        ``detail`` 含 ``T``、``nll``、``nll_T1``（T=1 基线 NLL）、``nll_gain``、
        ``grid``（每个 T 的 NLL 列表）、``n_samples``、``n_classes``、``classes``、
        ``targets``（正确类下标列表）。

    Raises
    ------
    ValueError
        ``probs``/``y``/``classes`` 非法、样本为空或温度网格非法。
    """
    is_dict_list = isinstance(probs, (list, tuple)) and len(probs) > 0 and isinstance(probs[0], dict)
    P, yy, cols = _coerce_probs_y(probs, y, classes, auto_from_dict=is_dict_list)
    assert yy is not None
    T_grid = _default_temp_grid(grid)

    rows: list[dict[str, float]] = []
    nll_by_T: dict[float, float] = {}
    for T in T_grid:
        loss = nll_of(P, yy, T)
        nll_by_T[float(T)] = loss
        rows.append({"T": float(T), "nll": loss})
    nll_T1 = nll_by_T.get(1.0)
    if nll_T1 is None:
        nll_T1 = nll_of(P, yy, 1.0)

    # 平局（NLL 差 < 1e-12）→ 更接近 1.0 → 更小 T
    best = min(rows, key=lambda r: (round(r["nll"], 12), abs(r["T"] - 1.0), r["T"]))
    T_star = float(best["T"])
    detail: dict[str, Any] = {
        "T": T_star,
        "nll": float(best["nll"]),
        "nll_T1": float(nll_T1),
        "nll_gain": float(nll_T1 - best["nll"]),
        "grid": rows,
        "n_samples": int(P.shape[0]),
        "n_classes": int(P.shape[1]),
        "classes": cols,
        "targets": [int(v) for v in yy.tolist()],
        "T_selection": "min NLL; tie → closest to 1.0",
    }
    return T_star, detail


# --------------------------------------------------------------------------- #
# 策略 / 概率字典 / 判定
# --------------------------------------------------------------------------- #
def _base_thresholds(policy: Any) -> tuple[float, float, float]:
    """取基线策略的 (t_hv, t_low, t_noise)：优先 HV9Policy 的平铺字段（decide 实际使用的），
    再回退到 ``thresholds`` 字典。"""
    th = dict(getattr(policy, "thresholds", {}) or {})
    defaults = {"t_hv": 0.60, "t_low": 0.35, "t_noise": 0.60}

    def pick(name: str) -> float:
        v = getattr(policy, name, None)
        if v is None:
            v = th.get(name, defaults[name])
        return float(v)

    return pick("t_hv"), pick("t_low"), pick("t_noise")


def _make_policy(
    base_policy: Any,
    *,
    t_hv: float | None = None,
    t_low: float | None = None,
    t_noise: float | None = None,
    temperature: float | None = None,
) -> Any:
    """由基线 ``HV9Policy`` 派生新策略：同时写平铺字段（decide 使用）与 ``thresholds``
    字典（兼容/留档），其余字段（type_prior / protocol / metrics 等）原样保留。"""
    if not hasattr(base_policy, "to_dict"):
        raise TypeError(f"base_policy 需为 HV9Policy（提供 to_dict），实际：{type(base_policy).__name__}")
    d = base_policy.to_dict()
    b_hv, b_low, b_noise = _base_thresholds(base_policy)
    new_hv = b_hv if t_hv is None else float(t_hv)
    new_low = b_low if t_low is None else float(t_low)
    new_noise = b_noise if t_noise is None else float(t_noise)
    if t_hv is not None or t_low is not None or t_noise is not None:
        d["t_hv"], d["t_low"], d["t_noise"] = new_hv, new_low, new_noise
        th = dict(d.get("thresholds") or {})
        th.update({"t_hv": new_hv, "t_low": new_low, "t_noise": new_noise})
        d["thresholds"] = th
    if temperature is not None:
        temp = float(temperature)
        if not np.isfinite(temp) or temp <= 0:
            raise ValueError(f"温度 T 必须为正的有限数，实际：{temperature!r}")
        d["temperature"] = temp
    return hv9_analyzer.HV9Policy.from_dict(d)


def _recal_policy_dict(
    base_policy: Any,
    *,
    temperature: float,
    t_hv: float,
    t_low: float,
    t_noise: float,
) -> dict:
    """生成 recal policy 字典：在 ``base_policy.to_dict()`` 上改 temperature/阈值并加
    ``-recal`` 版本后缀；type_prior / protocol / mask_feasible / classes 等原值保留。"""
    d = base_policy.to_dict()
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError(f"温度 T 必须为正的有限数，实际：{temperature!r}")
    d["temperature"] = temp
    d["t_hv"] = float(t_hv)
    d["t_low"] = float(t_low)
    d["t_noise"] = float(t_noise)
    th = dict(d.get("thresholds") or {})
    th.update({"t_hv": float(t_hv), "t_low": float(t_low), "t_noise": float(t_noise)})
    d["thresholds"] = th
    base_version = str(d.get("version") or "hv9")
    if not base_version.endswith("-recal"):
        d["version"] = f"{base_version}-recal"
    return d


def _raw_dict_for_decide(raw: dict) -> dict[str, float]:
    """把 raw（``probs`` 可为数组或 dict）转成 ``decide`` 所需的 {HV9_ALL_CLASSES: 概率}。"""
    probs = raw.get("probs")
    if probs is None:
        raise ValueError(f"raw 缺少 probs（file={raw.get('file')!r}）")
    if isinstance(probs, dict):
        d = {str(k): float(v) for k, v in probs.items()}
    else:
        arr = np.asarray(probs, dtype=float).reshape(-1)
        cls = raw.get("classes")
        if cls is None:
            cls = list(HV9_ALL_CLASSES)
        cls = [str(c) for c in cls]
        if len(cls) != arr.size:
            raise ValueError(f"raw probs 长度（{arr.size}）与 classes（{len(cls)}）不一致")
        d = {c: float(v) for c, v in zip(cls, arr)}
    out: dict[str, float] = {}
    for c in HV9_ALL_CLASSES:
        v = float(d.get(c, 0.0))
        out[c] = v if (np.isfinite(v) and v > 0.0) else 0.0
    return out


def _temper_probs_dict(raw: dict[str, float], T: float) -> dict[str, float]:
    """对 {class: prob} 做温度缩放：``p^(1/T)`` 归一化（与 ``HV9Analyzer.raw_probs`` 同式）。"""
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"温度 T 必须为正的有限数，实际：{T!r}")
    vals = {c: max(float(raw.get(c, 0.0)), 0.0) for c in HV9_ALL_CLASSES}
    if abs(T - 1.0) <= 1e-12:
        tot = sum(vals.values())
        if tot <= 1e-12:
            return {c: 0.0 for c in HV9_ALL_CLASSES}
        return {c: v / tot for c, v in vals.items()}
    inv = 1.0 / T
    scaled = {c: (v ** inv if v > 0.0 else 0.0) for c, v in vals.items()}
    tot = sum(scaled.values())
    if tot <= 1e-12:
        base_tot = sum(vals.values())
        if base_tot <= 1e-12:
            return {c: 0.0 for c in HV9_ALL_CLASSES}
        return {c: v / base_tot for c, v in vals.items()}
    return {c: v / tot for c, v in scaled.items()}


def _raw_array(raw: dict, classes: list[str]) -> np.ndarray:
    """把 raw 的 probs 对齐成 ``classes`` 顺序的一维数组（供温度拟合使用）。"""
    probs = raw.get("probs")
    if probs is None:
        raise ValueError(f"raw 缺少 probs（file={raw.get('file')!r}）")
    if isinstance(probs, dict):
        arr = np.asarray([float(probs.get(c, 0.0)) for c in classes], dtype=float)
    else:
        arr = np.asarray(probs, dtype=float).reshape(-1)
        raw_cls = raw.get("classes")
        if raw_cls is not None:
            raw_cls = [str(c) for c in raw_cls]
            if len(raw_cls) != arr.size:
                raise ValueError(f"raw probs 长度（{arr.size}）与 classes（{len(raw_cls)}）不一致")
            if raw_cls != list(classes):
                m = {c: float(v) for c, v in zip(raw_cls, arr)}
                arr = np.asarray([m.get(c, 0.0) for c in classes], dtype=float)
        elif arr.size != len(classes):
            raise ValueError(f"raw probs 长度（{arr.size}）与模型 classes（{len(classes)}）不一致")
    if arr.size != len(classes):
        raise ValueError(f"raw probs 长度（{arr.size}）与模型 classes（{len(classes)}）不一致")
    return arr


def _decision_rows(
    tempered: list[dict[str, float]],
    raws: list[dict],
    rows_meta: list[dict] | None,
    analyzer: Any,
    profile: str = DEFAULT_PROFILE,
    *,
    exclude: set[int] | None = None,
) -> list[dict]:
    """对已温度缩放的 raw 概率逐条调用 ``analyzer.decide``，生成 metrics 行。"""
    exclude = set(exclude or ())
    out: list[dict] = []
    result_profile = "hv9_proto" if bool(getattr(getattr(analyzer, "policy", None), "protocol", False)) else "hv9"
    for i, rp in enumerate(tempered):
        if i in exclude:
            continue
        raw = raws[i]
        meta = rows_meta[i] if rows_meta is not None else raw
        file_path = meta.get("file", raw.get("file"))
        try:
            res = analyzer.decide(rp, fc_hz=raw.get("fc_hz"), fs_hz=raw.get("fs_hz"))
        except TypeError as exc:
            raise RuntimeError(
                "analyzer.decide 调用失败：需要 decide(raw: dict, *, fc_hz, fs_hz) 接口"
                f"（当前 analyzer 可能尚未支持温度/阈值重标）：{exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - 带文件名包装
            raise ValueError(f"决策失败（{file_path}）：{type(exc).__name__}: {exc}") from exc
        if not isinstance(res, dict):
            raise ValueError(f"analyzer.decide 应返回 dict，实际 {type(res).__name__}（{file_path}）")
        row: dict[str, Any] = {
            "file": file_path,
            "truth": meta.get("truth"),
            "family": res.get("family"),  # 预测族（metrics 约定）
            "pred_class": res.get("pred_class"),
            "label": meta.get("label"),
            "snr_db": meta.get("snr_db"),
            "fc_hz": raw.get("fc_hz"),
            "fs_hz": raw.get("fs_hz"),
            "is_high_value": bool(res.get("is_high_value", False)),
            "reason": str(res.get("reason", "")),
            "confidence": _float_or_none(res.get("confidence")),
            "verdict": res.get("verdict") or _verdict_of(res),
            "evidence": res.get("evidence"),
            "result_profile": result_profile,
        }
        if profile == "hv9_proto":
            row["identifiable"] = True
        elif meta.get("identifiable") is not None:
            row["identifiable"] = bool(meta["identifiable"])
        out.append(row)
    return out


def _threshold_grid(
    base_policy: Any, grid: dict[str, Sequence[float]] | None = None
) -> tuple[list[float], list[float], list[float], tuple[float, float, float]]:
    """生成阈值候选网格：默认网格 + 基线阈值（保证“沿用基线”候选一定在网格内）。"""
    g = dict(grid or {})
    unknown = [k for k in g if k not in _GRID_KEYS]
    if unknown:
        raise ValueError(f"未知的阈值网格键：{unknown}（允许：{list(_GRID_KEYS)}）")
    bt_hv, bt_low, bt_noise = _base_thresholds(base_policy)

    def vals(key: str, default: Sequence[float], base: float) -> list[float]:
        raw = list(g.get(key, default))
        if not raw:
            raise ValueError(f"阈值网格 {key} 为空")
        out: list[float] = []
        for v in raw:
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"阈值网格 {key} 含非数值：{v!r}") from exc
            if not np.isfinite(fv):
                raise ValueError(f"阈值网格 {key} 含非有限值：{v!r}")
            out.append(round(fv, 4))
        base_r = round(base, 4)
        if base_r not in out:
            out.append(base_r)
        return sorted(set(out))

    return (
        vals("t_hv", T_HV_GRID, bt_hv),
        vals("t_low", T_LOW_GRID, bt_low),
        vals("t_noise", T_NOISE_GRID, bt_noise),
        (bt_hv, bt_low, bt_noise),
    )


def _score_of(summary: dict) -> dict:
    """综合分与验收项通过数：优先验收项通过数，其次
    ``pd_10_15 + 0.4*pd_0_5 + 0.5*type_acc - 3*false_accept``。"""
    m = summary.get("measured", {}) or {}
    checks = summary.get("checks", {}) or {}
    n_pass = int(sum(1 for c in checks.values() if c.get("pass")))
    pd05 = float(m.get("pd_0_5db") or 0.0)
    pd1015 = float(m.get("pd_10_15db") or 0.0)
    ta = float(m.get("type_acc") or 0.0)
    fa = float(m.get("false_accept") or 0.0)
    composite = pd1015 + 0.4 * pd05 + 0.5 * ta - 3.0 * fa
    return {
        "n_checks_pass": n_pass,
        "composite": round(composite, 6),
        "pd_10_15db": round(pd1015, 4),
        "pd_0_5db": round(pd05, 4),
        "type_acc": round(ta, 4),
        "false_accept": round(fa, 4),
    }


def _check_candidate(
    base_policy: Any,
    temperatures: list[float],
    raw_dicts: list[dict[str, float]],
    raws: list[dict],
    rows_meta: list[dict],
    grid: tuple[list[float], list[float], list[float]],
    bt: tuple[float, float, float],
    profile: str,
    exclude: set[int],
    analyzer: Any,
) -> list[dict]:
    """遍历 (T, t_hv, t_low, t_noise) 候选，返回完整候选列表（含 rows/summary）。"""
    hv_vals, low_vals, noise_vals = grid
    bt_hv, bt_low, bt_noise = bt
    model = getattr(analyzer, "model", None)
    use_copies = model is not None and hasattr(model, "classes")
    old_policy = getattr(analyzer, "policy", None)
    candidates: list[dict] = []
    try:
        for T in temperatures:
            tempered = [_temper_probs_dict(d, T) for d in raw_dicts]
            for t_hv, t_low, t_noise in product(hv_vals, low_vals, noise_vals):
                policy = _make_policy(
                    base_policy, t_hv=t_hv, t_low=t_low, t_noise=t_noise, temperature=T
                )
                if use_copies:
                    try:
                        dec_analyzer = hv9_analyzer.HV9Analyzer(model, policy)
                    except Exception as exc:  # noqa: BLE001
                        raise ValueError(f"构造候选 analyzer 失败：{type(exc).__name__}: {exc}") from exc
                else:
                    if not hasattr(analyzer, "policy"):
                        raise ValueError("注入的 analyzer 既无 model.classes 也无 policy，无法做阈值重标")
                    analyzer.policy = policy
                    dec_analyzer = analyzer
                rows = _decision_rows(tempered, raws, rows_meta, dec_analyzer, profile, exclude=exclude)
                if not rows:
                    raise ValueError("候选策略下没有可评样本（exclude 过滤后为空）")
                summary = hv9_metrics.summarize(rows)
                score = _score_of(summary)
                dist = round(abs(t_hv - bt_hv) + abs(t_low - bt_low) + abs(t_noise - bt_noise), 6)
                candidates.append(
                    {
                        "t_hv": float(t_hv),
                        "t_low": float(t_low),
                        "t_noise": float(t_noise),
                        "temperature": float(T),
                        "summary": summary,
                        "rows": rows,
                        "score": score,
                        "dist": dist,
                    }
                )
    finally:
        if not use_copies and old_policy is not None and hasattr(analyzer, "policy"):
            analyzer.policy = old_policy
    return candidates


def _pick_best(candidates: list[dict]) -> tuple[dict, list[dict]]:
    """按（验收项通过数↓，综合分↓，离基线阈值距离↑，候选顺序）选最优并返回排序列表。"""
    order = sorted(
        range(len(candidates)),
        key=lambda i: (
            -candidates[i]["score"]["n_checks_pass"],
            -candidates[i]["score"]["composite"],
            candidates[i]["dist"],
            i,
        ),
    )
    return candidates[order[0]], [candidates[i] for i in order]


def _candidate_brief(c: dict) -> dict:
    """候选的紧凑摘要（不含 rows/完整 summary；用于报告 JSON）。"""
    return {
        "t_hv": c["t_hv"],
        "t_low": c["t_low"],
        "t_noise": c["t_noise"],
        "temperature": c["temperature"],
        "n_checks_pass": c["score"]["n_checks_pass"],
        "composite": c["score"]["composite"],
        "dist_to_base": c["dist"],
        "measured": c["summary"].get("measured", {}),
    }


def tune_policy(
    analyzer: Any,
    raws: list[dict],
    rows_meta: list[dict] | None = None,
    *,
    base_policy: Any = None,
    grid: dict[str, Sequence[float]] | None = None,
    temperature: float | None = None,
    profile: str = DEFAULT_PROFILE,
    exclude: Sequence[int] | None = None,
) -> dict:
    """在阈值网格上重标 ``t_hv`` / ``t_low`` / ``t_noise``（可选同时做温度缩放）。

    Parameters
    ----------
    analyzer:
        ``HV9Analyzer`` 或提供 ``model.classes`` / ``policy.to_dict()`` /
        ``decide(raw, *, fc_hz, fs_hz)`` 的兼容对象。每条只做决策、不做特征提取。
    raws:
        每条样本的原始（未温度缩放）概率与元信息：``{"probs": 数组或 dict,
        "classes"?: 列顺序, "file", "truth", "fc_hz", "fs_hz", "snr_db"?,
        "label"?, "identifiable"?}``。概率先按 ``temperature`` 做 ``p^(1/T)``
        归一化（与 ``HV9Analyzer.raw_probs`` 同式），再交 ``analyzer.decide``。
    rows_meta:
        可选元信息列表（与 ``raws`` 等长）；缺省直接用 ``raws`` 自身。
    base_policy:
        基线 ``HV9Policy``；缺省取 ``analyzer.policy``。
    grid:
        阈值网格，可覆盖 ``t_hv`` / ``t_low`` / ``t_noise``；默认
        :data:`T_HV_GRID` / :data:`T_LOW_GRID` / :data:`T_NOISE_GRID`，
        并自动并入基线阈值。``t_noise`` 网格含基线值即等价“固定沿用”。
    temperature:
        用于决策的温度；缺省取基线策略的 ``temperature``（通常 1.0）。
    profile:
        ``hv9`` / ``hv9_proto``；``hv9_proto`` 时行内 ``identifiable=True``。
    exclude:
        不参与本次评分的样本下标（如 truth 不在模型类别中的样本，可仍用于 before）。

    Returns
    -------
    dict
        ``best``（含 ``t_hv``/``t_low``/``t_noise``/``temperature``/``summary``/
        ``rows``/``score``）、``ranking`` 与 ``candidates``（紧凑摘要，已排序）、
        ``n_candidates``、``temperature``、``grid``、``base_thresholds``。
    """
    if profile not in PROFILES:
        raise ValueError(f"不支持的 profile={profile!r}（可选：{', '.join(PROFILES)}）")
    if base_policy is None:
        base_policy = getattr(analyzer, "policy", None)
    if base_policy is None:
        raise ValueError("缺少 base_policy：请传入 base_policy 或提供带 .policy 的 analyzer")
    if not hasattr(base_policy, "to_dict"):
        raise ValueError(f"base_policy 需为 HV9Policy（提供 to_dict），实际：{type(base_policy).__name__}")
    if not hasattr(analyzer, "decide"):
        raise ValueError("analyzer 缺少 decide 方法")
    if not raws:
        raise ValueError("raws 为空：没有可重标的样本")
    meta_list = list(rows_meta) if rows_meta is not None else list(raws)
    if len(meta_list) != len(raws):
        raise ValueError(f"rows_meta 长度（{len(meta_list)}）与 raws（{len(raws)}）不一致")

    T = float(temperature if temperature is not None else (getattr(base_policy, "temperature", 1.0) or 1.0))
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"temperature 必须为正的有限数，实际：{temperature!r}")
    hv_vals, low_vals, noise_vals, bt = _threshold_grid(base_policy, grid)
    exclude_set = {int(i) for i in (exclude or ())}
    if any(i < 0 or i >= len(raws) for i in exclude_set):
        raise ValueError(f"exclude 下标越界：{sorted(exclude_set)}（样本数 {len(raws)}）")
    if len(exclude_set) >= len(raws):
        raise ValueError("exclude 排除了全部样本，无法重标")

    raw_dicts = [_raw_dict_for_decide(r) for r in raws]
    candidates = _check_candidate(
        base_policy=base_policy,
        temperatures=[T],
        raw_dicts=raw_dicts,
        raws=raws,
        rows_meta=meta_list,
        grid=(hv_vals, low_vals, noise_vals),
        bt=bt,
        profile=profile,
        exclude=exclude_set,
        analyzer=analyzer,
    )
    best, ordered = _pick_best(candidates)
    return {
        "best": best,
        "ranking": [_candidate_brief(c) for c in ordered[:10]],
        "candidates": [_candidate_brief(c) for c in ordered],
        "n_candidates": len(candidates),
        "temperature": float(T),
        "grid": {"t_hv": hv_vals, "t_low": low_vals, "t_noise": noise_vals},
        "base_thresholds": {"t_hv": bt[0], "t_low": bt[1], "t_noise": bt[2]},
        "exclude": sorted(exclude_set),
    }


# --------------------------------------------------------------------------- #
# 特征提取与原始概率
# --------------------------------------------------------------------------- #
def _extract_raws(records: list[dict], model: Any, *, profile: str = DEFAULT_PROFILE) -> tuple[list[dict], list[str]]:
    """逐条加载 IQ → ``extract_hv9`` → ``vector`` → 模型 ``proba``，返回未缩放 raw 列表。

    返回 ``(raws, classes)``：``classes = model.classes``（概率列顺序）；
    ``raws[i] = {"probs": 与 classes 对齐的 ndarray, "classes": classes,
    "file", "truth", "family", "label", "snr_db", "fc_hz", "fs_hz",
    "identifiable"?}``。
    """
    if model is None:
        raise ValueError("缺少模型：无法提取原始概率")
    if not hasattr(model, "classes") or not hasattr(model, "proba"):
        raise ValueError("model 需提供 classes 与 proba(X)（FamilyModel 接口）")
    classes = [str(c) for c in model.classes]
    if not classes:
        raise ValueError("模型 classes 为空")

    xs: list[np.ndarray] = []
    metas: list[dict] = []
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("file") or not rec.get("truth"):
            raise ValueError(f"记录格式非法（需含 file 与 truth）：{rec!r}")
        file_path = str(rec["file"])
        try:
            iq, fs_file, fc_file = sigmf.load_recording(file_path)
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError(f"记录加载失败（{file_path}）：{exc}") from exc
        fs_raw = rec.get("fs_hz") if rec.get("fs_hz") is not None else fs_file
        if fs_raw is None or not np.isfinite(float(fs_raw)) or float(fs_raw) <= 0:
            raise ValueError(f"记录缺少有效采样率 fs_hz（记录与文件均未提供）：{file_path}")
        fs = float(fs_raw)
        fc_raw = rec.get("fc_hz") if rec.get("fc_hz") is not None else fc_file
        fc: float | None = None
        if fc_raw is not None and np.isfinite(float(fc_raw)):
            fc = float(fc_raw)
        try:
            ext = hv9_feat.extract_hv9(np.asarray(iq, dtype=np.complex128), fs, fc)
            f = ext["feats"] if isinstance(ext, dict) and "feats" in ext else ext
            x = hv9_feat.vector(f)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"特征提取失败（{file_path}）：{type(exc).__name__}: {exc}") from exc
        xs.append(np.asarray(x, dtype=float).reshape(-1))
        meta: dict[str, Any] = {
            "file": file_path,
            "truth": rec["truth"],
            "family": rec.get("family", rec["truth"]),
            "label": rec.get("label"),
            "snr_db": rec.get("snr_db"),
            "fc_hz": fc,
            "fs_hz": fs,
        }
        if rec.get("identifiable") is not None:
            meta["identifiable"] = bool(rec["identifiable"])
        metas.append(meta)

    if not xs:
        raise ValueError("没有可提取特征的样本")
    X = np.vstack(xs)
    try:
        P = np.asarray(model.proba(X), dtype=float)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"模型 proba 失败（n={len(xs)}，特征维度 {X.shape[1]}；若 artifacts 正在重训/维度暂不匹配，请稍后重试）："
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if P.ndim != 2 or P.shape != (len(xs), len(classes)):
        raise ValueError(
            f"模型 proba 输出形状 {P.shape} 与 (n={len(xs)}, n_classes={len(classes)}) 不符；"
            "请确认特征维度与 artifacts 一致（lead 重训期间可能短暂不匹配）"
        )
    if not np.all(np.isfinite(P)):
        raise ValueError("模型 proba 输出含 NaN/Inf")
    if np.any(P < 0):
        raise ValueError("模型 proba 输出含负值")
    sums = P.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("模型 proba 存在全零行")
    P = P / sums

    raws: list[dict] = []
    for i, meta in enumerate(metas):
        raw = dict(meta)
        raw["probs"] = P[i].copy()
        raw["classes"] = classes
        raws.append(raw)
    return raws, classes


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def _build_md(result: dict, name: str) -> str:
    role = result["role"]
    src = result["source"]
    guard = result["guard"]
    temp = result["temperature_fit"]
    before = result["before"]
    after = result["after"]
    cmp_ = result["comparison"]
    applied = result["applied"]
    selected = result["thresholds"]["selected"]
    base_th = result["thresholds"]["base"]
    guard_note = "已触发（--force 放行）" if guard["triggered"] else ("通过" if not guard["forced"] else "通过（--force）")

    lines: list[str] = []
    lines.append(f"# hv9 验证集重标报告：{name}")
    lines.append("")
    lines.append(
        f"> **数据源**：`{src['src']}`（{src['kind']}）；**角色**：`{role}`（{ROLE_DESCRIPTIONS[role]}）；"
        f"**profile**：`{result['profile']}`；**生成时间**：{result['generated_at']}"
    )
    lines.append(
        f"> **样本**：{src['n_records']} 条（n_hv={src['n_hv']}，n_ordinary={src['n_ordinary']}，"
        f"T 拟合样本 n_fit={temp['n_fit']}）；**护栏**：n_hv≥{guard['min_hv']}、n_ordinary≥{guard['min_ordinary']} → {guard_note}。"
    )
    lines.append(">")
    lines.append(f"> **in-sample 声明**：{IN_SAMPLE_WARNING}")
    lines.append(">")
    lines.append(f"> **角色声明**：{ROLE_DECLARATIONS[role]}")
    role_warning = result.get("role_warning")
    if role_warning:
        lines.append(">")
        lines.append(f"> **{role_warning}**")
    if applied["applied"]:
        lines.append(">")
        lines.append(
            f"> **已 --apply**：写入 `{applied['recal_path']}`（version=`{applied['recal_version']}`）与 `{applied['temperature_path']}`；"
            "**未改动**基线 `hv9_policy.json`。替换生产 policy 前必须在新数据上复验。"
        )
    else:
        lines.append(">")
        lines.append("> **未 --apply**：仅写本报告，未写 artifacts；确认后加 `--apply` 才会生成 `hv9_policy_recal.json` 与 `hv9_temperature.json`。")
    lines.append("")

    warnings = result.get("warnings") or []
    if warnings:
        lines.append("## ⚠ 注意")
        lines.append("")
        lines.extend(f"- {w}" for w in warnings)
        lines.append("")

    # ---- 样本与角色 ----
    lines.append("## 样本与角色")
    lines.append("")
    lines.append(
        _md_table(
            ["项", "值"],
            [
                ["数据源", f"`{src['src']}`（{src['kind']}）；roots={src['roots'] or '无（仅清单所在目录）'}"],
                ["角色", f"`{role}`（{ROLE_DESCRIPTIONS[role]}）"],
                ["profile", f"`{result['profile']}`（结果 meta.profile 分布：{result['result_profiles']}）"],
                ["样本数（总 / HV / ordinary）", f"{src['n_records']} / {src['n_hv']} / {src['n_ordinary']}"],
                ["温度拟合样本 n_fit（被排除）", f"{temp['n_fit']}（{len(temp['excluded'])}）"],
                ["小样本护栏", f"n_hv≥{guard['min_hv']}、n_ordinary≥{guard['min_ordinary']} → {guard_note}"],
                ["基线策略", f"version=`{result['baseline']['version']}`；temperature={result['baseline']['temperature']:g}；"
                           f"t_hv={base_th['t_hv']:g}，t_low={base_th['t_low']:g}，t_noise={base_th['t_noise']:g}；"
                           f"protocol={result['baseline']['protocol']}；type_prior={result['baseline']['type_prior']}；"
                           f"模型类别数 {result['baseline']['n_classes']}"],
                ["in-sample", "是（温度与阈值均在本批数据上拟合/选择）"],
            ],
        )
    )
    lines.append("")

    # ---- 温度拟合 ----
    lines.append("## 温度拟合（NLL 最小化）")
    lines.append("")
    lines.append(
        _md_table(
            ["项", "值"],
            [
                ["选中温度 T", f"**{temp['T']:g}**"],
                ["NLL @ T（拟合目标）", f"{temp['nll']:.6f}"],
                ["NLL @ T=1（基线）", f"{temp['nll_T1']:.6f}"],
                ["NLL 改善（T=1 − T*）", f"{temp['nll_gain']:+.6f}（nats/样本）"],
                ["拟合样本 / 类别数", f"{temp['n_fit']} / {temp['n_classes']}"],
                ["选择规则", f"{temp['T_selection']}；仅缩放置信度、不改变类别排序"],
                ["被排除于拟合的样本", (f"{len(temp['excluded'])} 条（truth 不在模型 classes 中；仍参与 before/after 指标）" if temp["excluded"] else "无")],
            ],
        )
    )
    lines.append("")
    lines.append("温度网格明细（T → NLL）：")
    lines.append("")
    grid_rows: list[list[Any]] = []
    for item in temp["grid"]:
        grid_rows.append([f"{item['T']:g}", f"{item['nll']:.6f}", "← 选中" if abs(item["T"] - temp["T"]) < 1e-9 else ""])
    lines.append(_md_table(["T", "NLL", ""], grid_rows))
    lines.append("")

    # ---- 阈值重标 ----
    lines.append("## 阈值重标（验收项通过数 → 综合分 → 贴近基线）")
    lines.append("")
    lines.append(
        _md_table(
            ["参数", "基线", "重标后", "候选网格"],
            [
                ["t_hv", f"{base_th['t_hv']:g}", f"**{selected['t_hv']:g}**", ", ".join(f"{v:g}" for v in result["thresholds"]["grid"]["t_hv"])],
                ["t_low", f"{base_th['t_low']:g}", f"**{selected['t_low']:g}**", ", ".join(f"{v:g}" for v in result["thresholds"]["grid"]["t_low"])],
                ["t_noise", f"{base_th['t_noise']:g}", f"**{selected['t_noise']:g}**", ", ".join(f"{v:g}" for v in result["thresholds"]["grid"]["t_noise"])],
                ["temperature", f"{result['baseline']['temperature']:g}", f"**{temp['T']:g}**", "见温度网格"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "选择标准：① 验收项通过数最大；② 综合分最大（`pd_10_15 + 0.4*pd_0_5 + 0.5*type_acc - 3*false_accept`）；"
        "③ 离基线阈值距离（|Δt_hv|+|Δt_low|+|Δt_noise|）最小；④ 网格顺序。"
    )
    lines.append("")
    lines.append("候选排名（前 10）：")
    lines.append("")
    rank_rows: list[list[Any]] = []
    for i, c in enumerate(result["tuning"]["ranking"], start=1):
        m = c["measured"]
        rank_rows.append(
            [
                i,
                f"{c['t_hv']:g}",
                f"{c['t_low']:g}",
                f"{c['t_noise']:g}",
                f"{c['n_checks_pass']}/{len(after['summary']['checks'])}",
                f"{c['composite']:+.4f}",
                f"{c['dist_to_base']:g}",
                f"{_pct(m.get('pd_0_5db'))} / {_pct(m.get('pd_10_15db'))}",
                f"{_pct(m.get('false_accept'))} / {_pct(m.get('type_acc'))}",
            ]
        )
    lines.append(
        _md_table(
            ["#", "t_hv", "t_low", "t_noise", "验收项", "综合分", "离基线", "Pd@0/−5 / Pd@−10/−15", "误收 / 型号"],
            rank_rows,
        )
    )
    lines.append(f"（共 {result['tuning']['n_candidates']} 个候选；完整列表见 JSON 的 `tuning.candidates`。）")
    lines.append("")

    # ---- before / after ----
    lines.append("## before / after 对比（同一验证集，in-sample）")
    lines.append("")
    lines.append(
        _md_table(
            ["指标", "before", "after", "Δ(百分点)"],
            [
                [c["name"], _pct(c["before"]), _pct(c["after"]), _pp(c["after"] - c["before"])]
                for c in cmp_["checks"].values()
            ],
        )
    )
    lines.append("")
    check_rows: list[list[Any]] = []
    before_checks = cmp_["before"]["checks"]
    after_checks = cmp_["after"]["checks"]
    for k, c in cmp_["checks"].items():
        bc = before_checks.get(k, {})
        ac = after_checks.get(k, {})
        check_rows.append(
            [
                f"{k}（{c['name']}）",
                f"{'≤' if k in hv9_metrics.LOWER_BETTER else '≥'} {c['target']:g}",
                f"{float(bc.get('value', 0.0)):.4f} → {'PASS' if bc.get('pass') else 'FAIL'}",
                f"{float(ac.get('value', 0.0)):.4f} → {'PASS' if ac.get('pass') else 'FAIL'}",
            ]
        )
    lines.append("验收项：")
    lines.append("")
    lines.append(_md_table(["验收项", "目标", "before", "after"], check_rows))
    lines.append("")
    by_snr_b = before["summary"].get("by_snr", {}) or {}
    by_snr_a = after["summary"].get("by_snr", {}) or {}
    snr_keys = [k for k in by_snr_a if k in by_snr_b]
    if snr_keys:
        snr_rows: list[list[Any]] = []
        for k in snr_keys:
            b, a = by_snr_b[k], by_snr_a[k]
            snr_rows.append([k, b.get("n"), _pct(b.get("pd")), a.get("n"), _pct(a.get("pd")), _pp((a.get("pd") or 0) - (b.get("pd") or 0))])
        lines.append("按 SNR 的检测率（HV 样本）：")
        lines.append("")
        lines.append(_md_table(["snr_db", "n(before)", "Pd(before)", "n(after)", "Pd(after)", "Δ(pp)"], snr_rows))
        lines.append("")
    lines.append(
        f"验收项通过数：before **{cmp_['before']['n_checks_pass']}/{len(cmp_['before']['checks'])}**"
        f"（total_pass={cmp_['before']['total_pass']}） → after **{cmp_['after']['n_checks_pass']}/{len(cmp_['after']['checks'])}**"
        f"（total_pass={cmp_['after']['total_pass']}）。"
    )
    lines.append("")

    # ---- 重标策略 ----
    lines.append("## 重标后的策略")
    lines.append("")
    rp = result["recal_policy"]
    lines.append(
        _md_table(
            ["字段", "基线", "重标后"],
            [
                ["version", result["baseline"]["version"], rp.get("version")],
                ["temperature", f"{result['baseline']['temperature']:g}", f"{rp.get('temperature'):g}"],
                ["t_hv", f"{base_th['t_hv']:g}", f"{rp.get('t_hv'):g}"],
                ["t_low", f"{base_th['t_low']:g}", f"{rp.get('t_low'):g}"],
                ["t_noise", f"{base_th['t_noise']:g}", f"{rp.get('t_noise'):g}"],
                ["type_prior（保留）", result["baseline"]["type_prior"], rp.get("type_prior")],
                ["protocol（保留）", result["baseline"]["protocol"], rp.get("protocol")],
                ["mask_feasible（保留）", result["baseline"]["mask_feasible"], rp.get("mask_feasible")],
            ],
        )
    )
    lines.append("")
    if applied["applied"]:
        lines.append(f"- 已写入：`{applied['recal_path']}`（recal policy）、`{applied['temperature_path']}`（温度拟合记录）。")
        lines.append("- 基线 `hv9_policy.json` **未被修改**；重标策略需在新数据上复验通过后，才可手工替换生产 policy。")
    else:
        lines.append("- 未写入 artifacts（未 --apply）；`recal_policy` 预览见 JSON 的 `recal_policy` 字段。")
    lines.append("")

    # ---- 复验流程与限制 ----
    lines.append("## 复验流程与限制")
    lines.append("")
    lines.append("1. 在新数据（独立验证集或锁定 test 集）上运行 `eval_hv9_external --role test` 复验（只评不调）。")
    lines.append("2. 复验通过后，才可将 `hv9_policy_recal.json` 的 `temperature` / `t_hv` / `t_low` / `t_noise` 合入 `hv9_policy.json`（或由 lead 在发布流程中替换）并重跑验收。")
    lines.append("3. 若复验不通过，回到新验证集重新采集数据/调整生成器或模型，不得用 test 集反复试错。")
    lines.append("")
    lines.extend(f"- {item}" for item in result.get("limitations") or [])
    lines.append("")

    # ---- 结论 ----
    lines.append("## 结论")
    lines.append("")
    lines.append(result["conclusion"])
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _default_prefix(src_path: Path) -> Path:
    name = src_path.resolve().name if src_path.is_dir() else src_path.stem
    return config.REPORTS / f"recal_{name}"


def _load_analyzer(
    model_path: str | Path | None,
    policy_path: str | Path | None,
    profile: str,
) -> tuple[Any, dict]:
    """加载基线 analyzer；返回 (analyzer, 来源信息)。"""
    use_proto = profile == "hv9_proto"
    if model_path is None and policy_path is None and use_proto:
        mp = Path(hv9_analyzer.PROTO_MODEL)
        pp = Path(hv9_analyzer.PROTO_POLICY)
    else:
        mp = Path(model_path) if model_path is not None else Path(
            hv9_analyzer.PROTO_MODEL if use_proto else hv9_analyzer.DEFAULT_MODEL
        )
        pp = Path(policy_path) if policy_path is not None else Path(
            hv9_analyzer.PROTO_POLICY if use_proto else hv9_analyzer.DEFAULT_POLICY
        )
    try:
        an = hv9_analyzer.load_hv9_defaults(model_path=model_path, policy_path=policy_path, protocol=use_proto)
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"加载 hv9 基线 analyzer 失败（model={mp}，policy={pp}）：{type(exc).__name__}: {exc}") from exc
    return an, {"analyzer": "defaults", "model_path": str(mp), "policy_path": str(pp)}


def run(
    src: str | Path,
    out_prefix: str | Path | None = None,
    *,
    profile: str = DEFAULT_PROFILE,
    role: str = DEFAULT_ROLE,
    roots: Any = (),
    apply: bool = False,
    force: bool = False,
    model_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    analyzer: Any = None,
    out_dir: str | Path | None = None,
    apply_path: str | Path | None = None,
    temperature_path: str | Path | None = None,
    grid: dict[str, Sequence[float]] | None = None,
    temp_grid: Sequence[float] | None = None,
    min_hv: int = MIN_HV,
    min_ordinary: int = MIN_ORDINARY,
) -> dict:
    """在验证集上重标温度与阈值，写出报告（并在 ``apply=True`` 时写 artifacts）。

    Parameters
    ----------
    src:
        带标签验证数据：含 ``dataset.json`` 的目录，或 CSV（列约定见
        ``eval_hv9_external``）。
    out_prefix:
        报告前缀；自动追加 ``.json`` / ``.md``；``None`` 时默认
        ``reports/recal_<名称>``。
    profile:
        ``hv9``（默认）或 ``hv9_proto``（协议仿真口径：加载 proto artifacts）。
    role:
        ``validation``（默认，正式口径）/ ``development``（允许 + 警告）/
        ``test``（**直接拒绝**：抛 ValueError，CLI 退出码 2）。
    roots:
        额外的相对路径解析根目录（传给 ``eval_hv9_external.collect``）。
    apply:
        是否写 artifacts（``hv9_policy_recal.json`` + ``hv9_temperature.json``）；
        默认 False 只写报告。**绝不写/覆盖 ``hv9_policy.json``**。
    force:
        小样本护栏（``n_hv < min_hv`` 或 ``n_ordinary < min_ordinary``）默认拒绝；
        ``force=True`` 才继续，并在报告与 warnings 标注。
    model_path, policy_path:
        覆盖默认 artifacts 路径（经 ``load_hv9_defaults``）。
    analyzer:
        注入基线 ``HV9Analyzer``（测试用；需提供 ``model.classes`` / ``model.proba``
        / ``policy.to_dict()`` / ``decide(raw, *, fc_hz, fs_hz)``）。给出时忽略
        ``model_path`` / ``policy_path``。
    out_dir:
        ``--apply`` 的 artifacts 输出目录（默认 ``newsig/artifacts``；测试传
        ``tmp_path``）。
    apply_path, temperature_path:
        显式指定 ``hv9_policy_recal.json`` / ``hv9_temperature.json`` 路径；给出时
        优先于 ``out_dir``。
    grid:
        阈值网格覆盖：``{"t_hv": [...], "t_low": [...], "t_noise": [...]}``。
    temp_grid:
        温度网格覆盖；默认 :data:`TEMP_GRID`。
    min_hv, min_ordinary:
        小样本护栏阈值（默认 30 / 30）。

    Returns
    -------
    dict
        报告内容（与 JSON 一致）。小样本被拒时返回 ``{"status": "rejected",
        "reason": "insufficient_samples", "message": ..., "guard": ...}`` 且不写文件；
        成功时 ``status == "ok"``，含 ``before`` / ``after`` / ``comparison`` /
        ``temperature_fit`` / ``thresholds`` / ``tuning`` / ``recal_policy`` /
        ``applied`` / ``warnings`` / ``limitations`` / ``json_path`` / ``md_path``。

    Raises
    ------
    ValueError
        ``profile``/``role`` 非法、``role="test"``、参数非法、数据/模型/特征/接口错误。
    FileNotFoundError
        数据源、记录文件或 artifacts 不存在。
    """
    t_start = time.perf_counter()
    if profile not in PROFILES:
        raise ValueError(f"不支持的 profile={profile!r}（可选：{', '.join(PROFILES)}）")
    role = str(role or DEFAULT_ROLE).strip().lower()
    if role not in ROLES:
        raise ValueError(f"不支持的 role={role!r}（可选：{', '.join(ROLES)}）")
    if role == "test":
        raise ValueError(
            "角色护栏：test 集锁定，不可用于调参/重标（calibrate_hv9 --role test 被拒绝）；"
            "请改用 --role validation（或 --role development 仅作 in-sample 参考）。"
        )
    for nm, val in (("min_hv", min_hv), ("min_ordinary", min_ordinary)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
            raise ValueError(f"{nm} 必须为非负整数，实际：{val!r}")
    min_hv, min_ordinary = int(min_hv), int(min_ordinary)

    src_path = Path(src)
    root_paths = ext._normalize_roots(roots)
    records = ext.collect(src_path, roots=root_paths)
    if not records:
        raise ValueError(f"数据集为空：{src_path}")

    n_hv = int(sum(1 for r in records if r["truth"] in _HV_SET))
    n_ordinary = len(records) - n_hv
    guard = {
        "min_hv": min_hv,
        "min_ordinary": min_ordinary,
        "n_hv": n_hv,
        "n_ordinary": n_ordinary,
        "triggered": bool(n_hv < min_hv or n_ordinary < min_ordinary),
        "forced": bool(force),
    }
    generated_at = _iso_now()
    if guard["triggered"] and not force:
        msg = (
            f"样本不足：n_hv={n_hv}（需 ≥{min_hv}），n_ordinary={n_ordinary}（需 ≥{min_ordinary}）；"
            "默认拒绝重标。确认继续请加 --force（报告将标注样本不足、温度/阈值不可靠、仅 in-sample 参考）。"
        )
        return {
            "schema": "newsig-hv9-recal-v1",
            "tool": "newsig.scripts.calibrate_hv9",
            "generated_at": generated_at,
            "status": "rejected",
            "reason": "insufficient_samples",
            "message": msg,
            "profile": profile,
            "role": role,
            "source": {
                "src": str(src_path.resolve()),
                "kind": ext._source_desc(src_path)[0],
                "roots": [str(r.resolve()) for r in root_paths],
                "n_records": len(records),
                "n_hv": n_hv,
                "n_ordinary": n_ordinary,
            },
            "guard": guard,
            "hint": "样本达标（n_hv≥min_hv 且 n_ordinary≥min_ordinary）后重跑，或使用 --force 明确接受 in-sample 不可靠结果。",
            "warnings": [],
            "out_prefix": None,
        }

    # ---- 基线 analyzer / 策略 ----
    if analyzer is not None:
        an = analyzer
        baseline_source: dict[str, Any] = {"analyzer": "injected", "model_path": None, "policy_path": None}
    else:
        an, baseline_source = _load_analyzer(model_path, policy_path, profile)
    policy = getattr(an, "policy", None)
    model = getattr(an, "model", None)
    if policy is None or not hasattr(policy, "to_dict"):
        raise ValueError("analyzer 缺少 policy（需 HV9Policy，提供 to_dict/thresholds）")
    if not hasattr(an, "decide"):
        raise ValueError("analyzer 缺少 decide 方法")
    if model is None or not hasattr(model, "classes") or not hasattr(model, "proba"):
        raise ValueError("analyzer.model 需提供 classes 与 proba(X)（FamilyModel 接口）")
    classes = [str(c) for c in model.classes]
    if not classes:
        raise ValueError("模型 classes 为空")
    base_T = float(getattr(policy, "temperature", 1.0) or 1.0)
    bt_hv, bt_low, bt_noise = _base_thresholds(policy)
    base_version = str(getattr(policy, "version", "hv9"))
    base_protocol = bool(getattr(policy, "protocol", False))
    base_type_prior = bool(getattr(policy, "type_prior", True))
    base_mask_feasible = bool(getattr(policy, "mask_feasible", True))

    warnings: list[str] = []
    role_warning = ROLE_WARNINGS[role]
    if role_warning:
        warnings.append(role_warning)
    if guard["triggered"]:
        warnings.append(
            f"小样本护栏已由 --force 放行：n_hv={n_hv}（<{min_hv} 或未达标），n_ordinary={n_ordinary}（需 ≥{min_ordinary}）；"
            "温度/阈值不可靠，结果仅作 in-sample 参考，须在更大样本上复验。"
        )
    if profile == "hv9_proto" and not base_protocol:
        warnings.append(
            "请求 profile=hv9_proto 但基线策略 protocol=False（canonical hv9 模型/策略）；重标结果按 hv9 口径解读，"
            "请确认是否缺少协议仿真 artifacts（hv9_family_proto.pkl / hv9_policy_proto.json）。"
        )
    if profile == "hv9" and base_protocol:
        warnings.append("请求 profile=hv9 但基线策略 protocol=True（协议仿真口径）；重标结果按 hv9_proto 口径解读。")

    # ---- 阈值/温度网格 ----
    hv_vals, low_vals, noise_vals, bt = _threshold_grid(policy, grid)
    T_grid = _default_temp_grid(temp_grid)

    # ---- 提取原始概率 ----
    raws, model_classes = _extract_raws(records, model, profile=profile)
    if model_classes != classes:
        classes = model_classes
    raw_dicts = [_raw_dict_for_decide(r) for r in raws]

    # ---- before：基线策略（含基线 temperature，通常 1.0） ----
    class_set = set(classes)
    excluded_fit = [i for i, r in enumerate(raws) if r["truth"] not in class_set]
    before_tempered = [_temper_probs_dict(d, base_T) for d in raw_dicts]
    before_rows = _decision_rows(before_tempered, raws, raws, an, profile)
    if not before_rows:
        raise ValueError("基线策略下没有可评样本")
    before_summary = hv9_metrics.summarize(before_rows)

    # ---- 温度拟合（对所有 truth 在模型类别中的样本；平局→接近 1.0） ----
    cmap = {c: i for i, c in enumerate(classes)}
    fit_idx = [i for i in range(len(raws)) if raws[i]["truth"] in cmap]
    fit_excluded = [
        {"file": raws[i].get("file"), "truth": raws[i].get("truth"), "reason": "truth 不在模型 classes 中"}
        for i in range(len(raws))
        if i not in set(fit_idx)
    ]
    if not fit_idx:
        raise ValueError(
            "无法拟合温度：没有任何样本的 truth 位于模型 classes 中；请检查数据集的 family 命名"
            f"（模型类别：{classes[:6]}{'…' if len(classes) > 6 else ''}）或 artifacts"
        )
    P_fit = np.vstack([_raw_array(raws[i], classes) for i in fit_idx])
    y_fit = [cmap[raws[i]["truth"]] for i in fit_idx]
    T_star, temp_detail = fit_temperature(P_fit, y_fit, classes, grid=T_grid)

    # ---- 阈值重标：用 T* 缩放后的概率重跑 decide ----
    tuning = tune_policy(
        an,
        raws,
        raws,
        base_policy=policy,
        grid={"t_hv": hv_vals, "t_low": low_vals, "t_noise": noise_vals},
        temperature=T_star,
        profile=profile,
        # 温度拟合排除 truth 不在模型 classes 中的样本；阈值评分不排除：
        # 这类样本（如 unseen/未知族）在 metrics 中计入 ordinary 侧，命中即算误收（开集惩罚）。
        exclude=(),
    )
    best = tuning["best"]
    after_rows: list[dict] = best["rows"]
    after_summary: dict = best["summary"]
    sel_hv, sel_low, sel_noise = float(best["t_hv"]), float(best["t_low"]), float(best["t_noise"])
    recal_dict = _recal_policy_dict(policy, temperature=T_star, t_hv=sel_hv, t_low=sel_low, t_noise=sel_noise)
    # round-trip 校验：确保落盘后可被 HV9Policy.from_dict 读取且字段一致
    loaded = hv9_analyzer.HV9Policy.from_dict(recal_dict)
    if (
        abs(float(loaded.t_hv) - sel_hv) > 1e-12
        or abs(float(loaded.t_low) - sel_low) > 1e-12
        or abs(float(loaded.t_noise) - sel_noise) > 1e-12
        or abs(float(loaded.temperature) - T_star) > 1e-12
    ):
        raise RuntimeError("recal policy round-trip 校验失败（字段未按预期保留）")

    # ---- before / after 对比 ----
    before_meas = before_summary["measured"]
    after_meas = after_summary["measured"]
    checks_cmp: dict[str, dict] = {}
    for k in after_summary["checks"]:
        bc = before_summary["checks"].get(k, {"value": 0.0, "target": after_summary["checks"][k]["target"], "pass": False, "name": after_summary["checks"][k]["name"]})
        ac = after_summary["checks"][k]
        checks_cmp[k] = {
            "name": ac["name"],
            "target": ac["target"],
            "before": bc["value"],
            "after": ac["value"],
            "pass_before": bool(bc["pass"]),
            "pass_after": bool(ac["pass"]),
        }
    comparison = {
        "measured": {
            k: {
                "name": _MEASURED_NAMES.get(k, k),
                "before": before_meas.get(k),
                "after": after_meas.get(k),
                "delta_pp": (
                    round((float(after_meas.get(k) or 0.0) - float(before_meas.get(k) or 0.0)) * 100.0, 2)
                    if before_meas.get(k) is not None and after_meas.get(k) is not None
                    else None
                ),
            }
            for k in _MEASURED_KEYS
        },
        "checks": {
            k: {"name": v["name"], "target": v["target"], "before": v["before"], "after": v["after"]}
            for k, v in checks_cmp.items()
        },
        "before": {
            "measured": before_meas,
            "checks": before_summary["checks"],
            "total_pass": before_summary["total_pass"],
            "n_checks_pass": int(sum(1 for c in before_summary["checks"].values() if c["pass"])),
        },
        "after": {
            "measured": after_meas,
            "checks": after_summary["checks"],
            "total_pass": after_summary["total_pass"],
            "n_checks_pass": int(sum(1 for c in after_summary["checks"].values() if c["pass"])),
        },
    }

    # ---- 报告路径与 artifacts 路径 ----
    name = src_path.resolve().name if src_path.is_dir() else src_path.stem
    if out_prefix is None:
        prefix = _default_prefix(src_path)
    else:
        prefix = Path(out_prefix)
        if prefix.suffix.lower() in (".json", ".md"):
            prefix = prefix.with_suffix("")
    json_path = Path(str(prefix) + ".json")
    md_path = Path(str(prefix) + ".md")

    art_dir = Path(out_dir) if out_dir is not None else config.ARTIFACTS
    recal_path = Path(apply_path) if apply_path is not None else art_dir / "hv9_policy_recal.json"
    temp_art_path = Path(temperature_path) if temperature_path is not None else art_dir / "hv9_temperature.json"
    # 安全护栏：绝不覆盖基线 policy / 现有 hv9_policy.json
    protected = {(config.ARTIFACTS / "hv9_policy.json").resolve()}
    if policy_path is not None:
        protected.add(Path(policy_path).resolve())
    if model_path is None and policy_path is None and profile == "hv9":
        protected.add(Path(hv9_analyzer.DEFAULT_POLICY).resolve())
    for p in (recal_path, temp_art_path):
        if p.resolve() in protected or p.name.lower() == "hv9_policy.json":
            raise ValueError(
                f"拒绝写入受保护文件：{p}（--apply 只允许写 hv9_policy_recal.json 与 hv9_temperature.json，绝不覆盖基线 hv9_policy.json）"
            )
    if recal_path.resolve() == temp_art_path.resolve():
        raise ValueError(f"recal policy 与 temperature 输出路径相同：{recal_path}；请分别指定 apply_path / temperature_path")

    result_profiles = {("hv9_proto" if base_protocol else "hv9"): len(before_rows)}
    mismatch_n = int(sum(1 for r in before_rows if r.get("result_profile") != profile))
    if mismatch_n:
        mismatch_warning = (
            f"基线策略 protocol={base_protocol}，与请求 profile={profile!r} 不一致（{mismatch_n}/{len(before_rows)} 条）；"
            "重标结果按基线策略实际口径解读。"
        )
        if mismatch_warning not in warnings:
            warnings.append(mismatch_warning)
    n_no_fc = int(sum(1 for r in raws if r.get("fc_hz") is None))
    if n_no_fc:
        warnings.append(
            f"{n_no_fc}/{len(raws)} 条样本缺少 fc（按 fc=None 判定）：规则不做频段否定，可能影响类型先验与验收项，"
            "请确认数据应提供 fc_hz（记录或文件）。"
        )

    # ---- apply：写 recal policy 与温度记录 ----
    applied: dict[str, Any] = {
        "requested": bool(apply),
        "applied": False,
        "recal_path": None,
        "temperature_path": None,
        "recal_version": None,
    }
    if apply:
        temp_payload: dict[str, Any] = {
            "schema": "newsig-hv9-temperature-v1",
            "tool": "newsig.scripts.calibrate_hv9",
            "generated_at": generated_at,
            "profile": profile,
            "role": role,
            "in_sample": True,
            "temperature": float(T_star),
            "nll": temp_detail["nll"],
            "nll_T1": temp_detail["nll_T1"],
            "nll_gain": temp_detail["nll_gain"],
            "grid": temp_detail["grid"],
            "T_selection": temp_detail["T_selection"],
            "n_samples": temp_detail["n_samples"],
            "n_classes": temp_detail["n_classes"],
            "classes": temp_detail["classes"],
            "source": {
                "src": str(src_path.resolve()),
                "kind": ext._source_desc(src_path)[0],
                "roots": [str(r.resolve()) for r in root_paths],
                "n_records": len(records),
                "n_hv": n_hv,
                "n_ordinary": n_ordinary,
                "n_fit": len(fit_idx),
                "excluded": fit_excluded,
            },
            "baseline": {
                "version": base_version,
                "temperature": base_T,
                "t_hv": bt_hv,
                "t_low": bt_low,
                "t_noise": bt_noise,
            },
            "note": (
                "in-sample 拟合的置信度温度（NLL 最小化）；只校准置信度、不改变类别排序。"
                "不得用 test 集拟合；须在独立验证集/锁定 test 集上复验后才可替换生产 policy。"
            ),
        }
        recal_path.parent.mkdir(parents=True, exist_ok=True)
        temp_art_path.parent.mkdir(parents=True, exist_ok=True)
        recal_path.write_text(json.dumps(recal_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_art_path.write_text(json.dumps(temp_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        applied.update(
            {
                "applied": True,
                "recal_path": str(recal_path),
                "temperature_path": str(temp_art_path),
                "recal_version": str(recal_dict.get("version")),
            }
        )

    # ---- 结论 ----
    b_pass = comparison["before"]["n_checks_pass"]
    a_pass = comparison["after"]["n_checks_pass"]
    n_ck = len(after_summary["checks"])
    parts: list[str] = [
        f"in-sample 重标（role=`{role}`）：T={T_star:g}（NLL {temp_detail['nll']:.4f} vs T=1 的 {temp_detail['nll_T1']:.4f}，"
        f"改善 {temp_detail['nll_gain']:+.4f}）；阈值 t_hv {bt_hv:g}→{sel_hv:g}，t_low {bt_low:g}→{sel_low:g}，t_noise {bt_noise:g}→{sel_noise:g}；"
        f"验收项通过 {b_pass}/{n_ck} → {a_pass}/{n_ck}。",
        (
            "已写入 recal policy 与温度记录（未改基线 hv9_policy.json）；下一步：在新数据（独立验证集或锁定 test 集）上运行 "
            "eval_hv9_external --role test 复验，通过前不得替换生产 policy。"
            if applied["applied"]
            else "未写 artifacts（未 --apply）；确认后加 --apply 生成 recal policy 与温度记录，再在新数据上复验。"
        ),
    ]
    if guard["triggered"]:
        parts.append("⚠ 样本不足（--force 放行）：温度/阈值不可靠，仅 in-sample 参考。")
    if role == "development":
        parts.append("⚠ 开发集数字不得作认证结论。")
    conclusion = " ".join(parts)

    result: dict[str, Any] = {
        "schema": "newsig-hv9-recal-v1",
        "tool": "newsig.scripts.calibrate_hv9",
        "generated_at": generated_at,
        "status": "ok",
        "in_sample": True,
        "profile": profile,
        "role": role,
        "role_description": ROLE_DESCRIPTIONS[role],
        "role_declaration": ROLE_DECLARATIONS[role],
        "role_warning": role_warning,
        "source": {
            "src": str(src_path.resolve()),
            "kind": ext._source_desc(src_path)[0],
            "roots": [str(r.resolve()) for r in root_paths],
            "n_records": len(records),
            "n_hv": n_hv,
            "n_ordinary": n_ordinary,
        },
        "guard": guard,
        "baseline": {
            **baseline_source,
            "version": base_version,
            "temperature": base_T,
            "t_hv": bt_hv,
            "t_low": bt_low,
            "t_noise": bt_noise,
            "protocol": base_protocol,
            "type_prior": base_type_prior,
            "mask_feasible": base_mask_feasible,
            "n_classes": len(classes),
            "classes": classes,
        },
        "temperature_fit": {
            "T": float(T_star),
            "nll": temp_detail["nll"],
            "nll_T1": temp_detail["nll_T1"],
            "nll_gain": temp_detail["nll_gain"],
            "grid": temp_detail["grid"],
            "T_selection": temp_detail["T_selection"],
            "n_samples": temp_detail["n_samples"],
            "n_classes": temp_detail["n_classes"],
            "n_fit": len(fit_idx),
            "excluded": fit_excluded,
        },
        "thresholds": {
            "base": {"t_hv": bt_hv, "t_low": bt_low, "t_noise": bt_noise},
            "grid": {"t_hv": hv_vals, "t_low": low_vals, "t_noise": noise_vals},
            "selected": {"t_hv": sel_hv, "t_low": sel_low, "t_noise": sel_noise},
        },
        "tuning": {
            "n_candidates": tuning["n_candidates"],
            "best": {
                "t_hv": sel_hv,
                "t_low": sel_low,
                "t_noise": sel_noise,
                "temperature": float(T_star),
                "score": best["score"],
                "dist_to_base": best["dist"],
            },
            "ranking": tuning["ranking"],
            "candidates": tuning["candidates"],
        },
        "before": {
            "summary": before_summary,
            "rows": before_rows,
            "ci95": ext.confidence_intervals(before_rows),
        },
        "after": {
            "summary": after_summary,
            "rows": after_rows,
            "ci95": ext.confidence_intervals(after_rows),
        },
        "comparison": comparison,
        "recal_policy": recal_dict,
        "applied": applied,
        "result_profiles": result_profiles,
        "n_no_fc": n_no_fc,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
        "conclusion": conclusion,
        "out_prefix": str(prefix),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "elapsed_s": None,
    }

    md_text = _build_md(result, name)
    result["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m newsig.scripts.calibrate_hv9",
        description=(
            "hv9 验证集重标（温度 + 阈值；in-sample）：--role validation 正式口径；"
            "--role test 直接拒绝；--role development 仅 in-sample 参考；仅 --apply 写 recal artifacts。"
        ),
    )
    parser.add_argument("--src", required=True, help="带标签验证数据：含 dataset.json（memsad-dataset-v1）的目录，或 CSV 文件")
    parser.add_argument("--out", default=None, help="报告前缀（默认 reports/recal_<名称>）；自动追加 .json/.md")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE, help=f"分析口径（默认 {DEFAULT_PROFILE}；hv9_proto 加载协议仿真 artifacts）")
    parser.add_argument(
        "--role",
        choices=ROLES,
        default=DEFAULT_ROLE,
        help="数据角色：validation（默认，正式口径）/ development（in-sample 参考+警告）/ test（锁定，直接拒绝，退出码 2）",
    )
    parser.add_argument("--apply", action="store_true", help="写 artifacts/hv9_policy_recal.json 与 hv9_temperature.json（绝不改 hv9_policy.json）")
    parser.add_argument("--force", action="store_true", help="放行小样本护栏（n_hv<30 或 n_ordinary<30）；报告标注样本不足、结果不可靠")
    parser.add_argument("--model", default=None, help="覆盖 hv9 模型路径（默认 artifacts/hv9_family.pkl）")
    parser.add_argument("--policy", default=None, help="覆盖基线策略路径（默认 artifacts/hv9_policy.json）")
    parser.add_argument("--root", action="append", default=[], help="相对路径解析根目录（可多次；先查清单所在目录，再查 roots）")
    parser.add_argument("--out-dir", default=None, help="--apply 的 artifacts 输出目录（默认 newsig/artifacts；测试可指向临时目录）")
    parser.add_argument("--min-hv", type=int, default=MIN_HV, help=f"小样本护栏：HV 最少样本数（默认 {MIN_HV}）")
    parser.add_argument("--min-ordinary", type=int, default=MIN_ORDINARY, help=f"小样本护栏：ordinary 最少样本数（默认 {MIN_ORDINARY}）")
    return parser


def main(argv: list[str] | None = None, *, analyzer: Any = None) -> int:
    """CLI 入口；返回退出码：0 成功，2 输入/角色/护栏/读取/接口错误。

    ``analyzer`` 仅供测试注入（CLI 调用时为 None，即按 ``--model/--policy`` 加载）。
    """
    args = _build_parser().parse_args(argv)
    try:
        result = run(
            args.src,
            args.out,
            profile=args.profile,
            role=args.role,
            roots=args.root or (),
            apply=args.apply,
            force=args.force,
            model_path=args.model,
            policy_path=args.policy,
            analyzer=analyzer,
            out_dir=args.out_dir,
            min_hv=args.min_hv,
            min_ordinary=args.min_ordinary,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[calibrate_hv9] 错误：{exc}", file=sys.stderr)
        return 2

    if result.get("status") == "rejected":
        print(f"[calibrate_hv9] {result.get('message', '样本不足，已拒绝重标')}", file=sys.stderr)
        return 2

    for w in result["warnings"]:
        print(f"[calibrate_hv9] 警告：{w}", file=sys.stderr)
    temp = result["temperature_fit"]
    sel = result["thresholds"]["selected"]
    cmp_ = result["comparison"]
    print(
        f"[calibrate_hv9] role={result['role']}；profile={result['profile']}；样本 {result['source']['n_records']}"
        f"（HV {result['source']['n_hv']} / ordinary {result['source']['n_ordinary']}）；in-sample"
    )
    print(
        f"[calibrate_hv9] T={temp['T']:g}（NLL {temp['nll']:.4f} vs T=1 {temp['nll_T1']:.4f}）；"
        f"阈值 t_hv={sel['t_hv']:g} t_low={sel['t_low']:g} t_noise={sel['t_noise']:g}；"
        f"验收项 {cmp_['before']['n_checks_pass']} → {cmp_['after']['n_checks_pass']}/{len(cmp_['after']['checks'])}"
    )
    if result["applied"]["applied"]:
        print(f"[calibrate_hv9] 已写入：{result['applied']['recal_path']} / {result['applied']['temperature_path']}（基线 hv9_policy.json 未改）")
    else:
        print("[calibrate_hv9] 未 --apply：只写报告，未写 artifacts")
    print(f"[calibrate_hv9] 报告：{result['json_path']} / {result['md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "nll_of",
    "fit_temperature",
    "tune_policy",
    "run",
    "main",
    "TEMP_GRID",
    "T_HV_GRID",
    "T_LOW_GRID",
    "T_NOISE_GRID",
    "MIN_HV",
    "MIN_ORDINARY",
    "PROFILES",
    "ROLES",
    "LIMITATIONS",
]
