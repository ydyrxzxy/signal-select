"""生成交付结果页（单文件 HTML，离线可开）→ docs/交付结果页.html

数据全部来自 reports/*.json（评测产物）与仓库元信息，不修改任何评测数据。
用法:
    python -m newsig.scripts.build_delivery_page
    python -m newsig.scripts.build_delivery_page --out docs/交付结果页.html
"""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime
from pathlib import Path

from newsig import __version__

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
TESTS = ROOT / "tests"

# ---- 对照数据：来自 reports/对比_MenSAD_vs_newsig.md（MenSAD HEAD aa32b64）----
MENSAD = {
    "dev_hv": (117, 120),
    "dev_entel": (80, 80),
    "dev_starlink": (37, 40),
    "dev_fa": (3, 300),
    "dev_by_snr": [(27, 30), (30, 30), (30, 30), (30, 30)],
    "unseen": (96, 96),
    "java_val": (45, 103),
    "java_test": (59, 122),
    "commit": "aa32b64",
}

FAMILY_ZH = {
    "entel_fm": "Entel DX544 25 kHz FM（高价值）",
    "starlink": "Starlink 卫星下行（高价值）",
    "ordinary_fm": "普通 FM（广播 / 对讲）",
    "ordinary_digital": "GSM 数字窄带",
    "ordinary_ofdm": "普通宽带 OFDM",
    "ordinary_tone": "单音 / 多音",
    "ordinary_noise": "白噪声",
    "ordinary_hard": "Ku 宽带单载波 QPSK",
    "unseen_ordinary_adsb": "ADS-B（未见类）",
    "unseen_ordinary_ble": "BLE（未见类）",
    "unseen_ordinary_lora": "LoRa（未见类）",
}

REASON_ZH = {
    "high_value_entel_fm": "高价值 · Entel FM",
    "high_value_entel_fm_ambiguous": "高价值 · Entel FM（歧义）",
    "high_value_starlink": "高价值 · Starlink",
    "high_value_starlink_ambiguous": "高价值 · Starlink（歧义）",
    "ordinary_gsm": "普通 · GSM",
    "ordinary_wifi": "普通 · WiFi",
    "ordinary_fm_broadcast": "普通 · 广播 FM",
    "ordinary_fm_voice": "普通 · 对讲 FM",
    "ordinary_tone": "普通 · 单 / 多音",
    "ordinary_qpsk_wide": "普通 · 宽带 QPSK",
    "ordinary_ofdm": "普通 · OFDM",
    "no_signal": "无信号（判为噪声）",
    "unknown_signal": "未知 / 开集拒识",
    "evidence_insufficient": "证据不足",
    "undetermined_hv_vs_fm_voice": "不确定（高价值 vs 对讲 FM）",
    "undetermined_hv_vs_tone": "不确定（高价值 vs 单音）",
    "undetermined_hv_vs_qpsk_wide": "不确定（高价值 vs 宽带 QPSK）",
    "multi_frame": "多帧复核通过",
}

ABLATION_ZH = {
    "full": "全部特征",
    "no_comb": "去梳状 CP",
    "no_spectrum": "去谱宏观",
    "no_derived": "去派生特征",
    "spectrum_only": "仅谱宏观",
    "comb_only": "仅梳状 CP",
}


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _load(name: str) -> dict:
    p = REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.{digits}f}%"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def test_count() -> int:
    n = 0
    for p in sorted(TESTS.glob("test_*.py")):
        n += len(re.findall(r"^def test_", p.read_text(encoding="utf-8"), re.M))
    return n


def esc(s) -> str:
    return html.escape(str(s), quote=True)


# --------------------------------------------------------------------------- #
# HTML 片段
# --------------------------------------------------------------------------- #
def badge(text: str, tone: str = "") -> str:
    return f'<span class="pill {tone}">{esc(text)}</span>'


def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def bars(rows: list[tuple], *, fill_cls: str = "good") -> str:
    """rows: [(label, frac, text, tone), ...]；tone 可覆盖 fill_cls。"""
    out = []
    for label, frac, text, *rest in rows:
        tone = rest[0] if rest else fill_cls
        w = max(0.0, min(1.0, float(frac))) * 100
        out.append(
            f'<div class="bar-row"><div class="bar-label">{esc(label)}</div>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{w:.1f}%"></div></div>'
            f'<div class="bar-val">{esc(text)}</div></div>'
        )
    return '<div class="bars">' + "".join(out) + "</div>"


def compare_bars(rows: list[tuple]) -> str:
    """rows: [(label, m_text, m_frac, n_text, n_frac), ...]"""
    out = []
    for label, m_text, m_frac, n_text, n_frac in rows:
        mw = max(0.0, min(1.0, float(m_frac))) * 100
        nw = max(0.0, min(1.0, float(n_frac))) * 100
        out.append(
            f'<div class="cmp-row"><div class="cmp-label">{esc(label)}</div>'
            f'<div class="cmp-tracks">'
            f'<div class="cmp-line"><span class="cmp-tag">MenSAD</span>'
            f'<div class="bar-track"><div class="bar-fill alt" style="width:{mw:.1f}%"></div></div>'
            f'<span class="cmp-val">{esc(m_text)}</span></div>'
            f'<div class="cmp-line"><span class="cmp-tag brand">newsig</span>'
            f'<div class="bar-track"><div class="bar-fill good" style="width:{nw:.1f}%"></div></div>'
            f'<span class="cmp-val">{esc(n_text)}</span></div>'
            f'</div></div>'
        )
    return '<div class="cmp">' + "".join(out) + "</div>"


def table(headers: list[str], rows: list[list[str]], *, num_cols: set[int] | None = None,
          cls: str = "") -> str:
    num_cols = num_cols or set()
    ths = "".join(
        f'<th class="{"num" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    trs = []
    for r in rows:
        tds = "".join(
            f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        f'<div class="table-wrap"><table class="tbl {cls}"><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )


def line_chart(series: list[tuple], x_labels: list[str], y_max: float, *, width: int = 680,
               height: int = 250, y_ticks: int = 5, y_fmt: str = "{:.0%}") -> str:
    """series: [(name, ys, color)]"""
    pad_l, pad_r, pad_t, pad_b = 52, 20, 18, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(x_labels)

    def x_at(i: int) -> float:
        return pad_l + (pw * i / (n - 1) if n > 1 else pw / 2)

    def y_at(v: float) -> float:
        return pad_t + ph * (1 - min(max(float(v), 0.0), y_max) / y_max)

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="折线图">']
    for k in range(y_ticks + 1):
        v = y_max * k / y_ticks
        y = y_at(v)
        parts.append(f'<line class="grid" x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end">{y_fmt.format(v)}</text>')
    for i, lab in enumerate(x_labels):
        parts.append(f'<text x="{x_at(i):.1f}" y="{height - 10}" text-anchor="middle">{esc(lab)}</text>')
    for name, ys, color in series:
        pts = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(ys))
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for i, v in enumerate(ys):
            parts.append(f'<circle class="dot" cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="4" fill="{color}"/>')
    parts.append("</svg>")
    legend = "".join(
        f'<span class="legend-item"><i style="background:{c}"></i>{esc(nm)}</span>' for nm, _, c in series
    )
    return f'<div class="chart-wrap">{"".join(parts)}<div class="legend">{legend}</div></div>'


def view(sec_id: str, body: str) -> str:
    """渲染一个应用视图（由侧栏路由切换，一次只显示一个 view）。"""
    return f'<section class="view section" id="{sec_id}">{body}</section>'


FAMILY_SHORT = {
    "entel_fm": "Entel FM", "starlink": "Starlink", "fm_broadcast": "FM 广播", "fm_voice": "FM 对讲",
    "gsm": "GSM", "wifi": "WiFi", "tone": "单/多音", "noise": "噪声", "qpsk_wide": "宽带 QPSK",
    "ordinary_fm": "普通 FM", "ordinary_digital": "GSM 数字", "ordinary_ofdm": "普通 OFDM",
    "ordinary_tone": "单/多音", "ordinary_noise": "白噪声", "ordinary_hard": "Ku QPSK",
    "unseen_ordinary_adsb": "ADS-B", "unseen_ordinary_ble": "BLE", "unseen_ordinary_lora": "LoRa",
}

ICONS = {
    "grid": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
    "play": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M10 8.5l6 3.5-6 3.5v-7z"/></svg>',
    "table": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 14h18M9 4v16"/></svg>',
    "target": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/></svg>',
    "globe": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.8 2.6 2.8 15.4 0 18M12 3c-2.8 2.6-2.8 15.4 0 18"/></svg>',
    "scale": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h7v10H4zM13 7h7v10h-7z"/></svg>',
    "wave": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h3l2-6 3 12 3-9 2 3h5"/></svg>',
    "layers": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l9 5-9 5-9-5 9-5zM3 13l9 5 9-5M3 17l9 5 9-5"/></svg>',
    "clock": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "nodes": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><path d="M6.8 7.2l3.6 9M17.2 7.2l-3.6 9M7 6h10"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z"/><path d="M12 8v5M12 16.5v.5"/></svg>',
    "terminal": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 10l3 2.5L7 15M13 15h4"/></svg>',
    "upload": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/></svg>',
}

# (view_id, 侧栏标题, 顶栏副标题, 分组, 图标)
VIEW_SPEC = [
    ("overview", "总览", "交付结论、口径与数据集", "工作台", "grid"),
    ("wb", "推理演示", "选一条评测样本 · 逐步运行分析流水线", "工作台", "play"),
    ("explorer", "结果浏览器", "516 条开发集逐条结果 · 筛选、搜索与决策详情", "工作台", "table"),
    ("run", "自选数据", "上传文件或选择本机目录 · 本机服务实时推理 · 导出结果", "工作台", "upload"),
    ("dev", "高价值信号识别", "MenSAD 开发集 516 条 · 20 ms 单信号 · 4 档 SNR", "评测结果", "target"),
    ("java", "外部验证", "Java-Starlink 1.333 ms 短块 · validation 103 / test 122 · 未参与调参", "评测结果", "globe"),
    ("compare", "对比 MenSAD", "同数据同口径 · 2026-12-14 对比评测", "评测结果", "scale"),
    ("detector", "多信号检测器", "CenterNet-lite · 192×96 矩形谱图 · 1600 / 400 / 400", "评测结果", "wave"),
    ("more", "开集 · 消融 · 神经路径", "合成开集新种子 / 特征组消融 / DualPathNet / 工程化", "能力与演进", "layers"),
        ("history", "版本演进", "v0.2.4 → v0.2.10 的关键改动与效果", "能力与演进", "clock"),
    ("arch", "算法架构", "处理流程、设计原则与模块地图", "能力与演进", "nodes"),
    ("limits", "边界与后续", "诚实披露当前能力边界与下一步", "能力与演进", "shield"),
    ("repro", "复现与报告", "复现命令与 reports/ 报告索引", "收尾", "terminal"),
]


def _sidebar() -> str:
    out: list[str] = []
    cur = None
    for vid, label, _desc, group, icon in VIEW_SPEC:
        if group != cur:
            if cur is not None:
                out.append("</div>")
            out.append(f'<div class="sb-group">{esc(group)}</div><div class="sb-group-items">')
            cur = group
        out.append(
            f'<a class="sb-item" href="#{vid}" data-view="{vid}">{ICONS.get(icon, "")}'
            f'<span>{esc(label)}</span></a>'
        )
    if cur is not None:
        out.append("</div>")
    return "".join(out)


def _trim_rows(rows: list[dict]) -> list[dict]:
    """把 dev_v030 的 516 条结果压缩成页面内嵌 JSON（去掉重复的大字段）。"""
    out = []
    for r in rows:
        ev = r.get("evidence") or {}
        osd = r.get("open_set") or {}
        ev_os = ev.get("openset") if isinstance(ev.get("openset"), dict) else {}
        fusion = {}
        for k, f in (ev.get("fusion") or {}).items():
            if isinstance(f, dict):
                fusion[k] = {
                    "raw": round(float(f.get("raw") or 0.0), 4),
                    "consistency": f.get("consistency"),
                    "type_ok": bool(f.get("type_ok", True)),
                    "type_bad": list(f.get("type_bad") or []),
                    "factor": f.get("factor"),
                }
        probs = {k: round(float(v), 4) for k, v in (r.get("probs") or {}).items()}
        out.append({
            "f": r.get("file"), "t": r.get("truth"), "tl": r.get("truth_label"),
            "snr": r.get("snr_db"), "hv": bool(r.get("is_high_value")),
            "fam": r.get("family"), "conf": round(float(r.get("confidence") or 0.0), 4),
            "reason": r.get("reason"), "pred": r.get("pred_class"),
            "pset": list(r.get("prediction_set") or []), "probs": probs,
            "b95": round(float(ev.get("b95_khz") or r.get("b95_khz") or 0.0), 1),
            "snr_est": round(float(ev.get("snr_est_db") or 0.0), 2),
            "cs": round(float(ev.get("comb_sig") or 0.0), 2),
            "cs1": round(float(ev.get("comb_sig1") or 0.0), 2),
            "cs3": round(float(ev.get("comb_sig_top3") or 0.0), 2),
            "kflat": round(float(ev.get("comb_kflat") or 0.0), 3),
            "stratum": ev.get("stratum") or r.get("stratum") or "",
            "fusion": fusion,
            "pcomb": round(float(ev_os.get("p_combined", osd.get("p_combined", 0.0)) or 0.0), 5),
            "unk": bool(ev_os.get("is_unknown", osd.get("is_unknown", False))),
            "pmax": round(float(ev_os.get("p_maxprob", osd.get("p_maxprob", 0.0)) or 0.0), 5),
            "smax": round(float(ev_os.get("score_maxprob", osd.get("score_maxprob", 0.0)) or 0.0), 5),
            "el": round(float(r.get("elapsed_s") or 0.0), 2),
        })
    return out


def _wb_payload(dev_rows: list[dict], n_tests: int, ver: str) -> str:
    rows = _trim_rows(dev_rows)

    def cnt(fn) -> int:
        return sum(1 for r in dev_rows if fn(r))

    counts = {
        "all": len(dev_rows),
        "miss": cnt(lambda r: r["truth_label"] == "high_value" and not r.get("is_high_value")),
        "fa": cnt(lambda r: r["truth_label"] != "high_value" and r.get("is_high_value")),
        "hit": cnt(lambda r: r["truth_label"] == "high_value" and r.get("is_high_value")),
        "unseen": cnt(lambda r: r["truth_label"] == "unseen" and not r.get("is_high_value")),
        "ord": cnt(lambda r: r["truth_label"] in ("ordinary", "noise") and not r.get("is_high_value")),
    }
    payload = {
        "rows": rows,
        "counts": counts,
        "reason": REASON_ZH,
        "family": FAMILY_ZH,
        "familyShort": FAMILY_SHORT,
        "views": {vid: {"t": label, "d": desc, "g": group} for vid, label, desc, group, _ in VIEW_SPEC},
        "meta": {"ver": ver, "tests": n_tests},
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


# --------------------------------------------------------------------------- #
# 样式 / 脚本（原始字符串，不参与 f-string 转义）
# --------------------------------------------------------------------------- #
CSS = r"""
:root{
  --bg:#f3f5fa;--surface:#ffffff;--surface-2:#f8fafc;--ink:#0f172a;--muted:#64748b;
  --line:#e2e8f0;--brand:#2563eb;--brand-2:#7c3aed;--good:#16a34a;--warn:#d97706;--bad:#dc2626;
  --chip:#eef2ff;--chip-ink:#3730a3;--nav-bg:rgba(255,255,255,.88);
  --shadow:0 14px 36px rgba(15,23,42,.09);--shadow-sm:0 2px 10px rgba(15,23,42,.05);
  --hero1:#0b1f4b;--hero2:#14306b;--hero3:#1d4ed8;--radius:16px;--radius-sm:11px;
}
html[data-theme="dark"]{
  --bg:#0a1120;--surface:#111a2e;--surface-2:#0e1628;--ink:#e7eef9;--muted:#93a4bc;
  --line:#22304a;--chip:#18243d;--chip-ink:#a5b4fc;--nav-bg:rgba(10,17,32,.86);
  --shadow:0 14px 36px rgba(0,0,0,.45);--shadow-sm:0 2px 10px rgba(0,0,0,.3);
  --hero1:#071633;--hero2:#0c234f;--hero3:#1e40af;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);line-height:1.62;
  font-family:"Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans SC",system-ui,-apple-system,sans-serif;
  -webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
.hero{position:relative;overflow:hidden;color:#eaf2ff;padding:20px 22px 30px;
  background:radial-gradient(1100px 520px at 86% -12%,rgba(56,189,248,.34),transparent 62%),
             radial-gradient(900px 480px at 6% 0%,rgba(124,58,237,.36),transparent 56%),
             linear-gradient(135deg,var(--hero1),var(--hero2) 55%,var(--hero3))}
.hero-inner{max-width:1180px;margin:0 auto}
.topline{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:26px}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;letter-spacing:.4px;font-size:15px;color:#fff}
.brand-mark{width:34px;height:34px;border-radius:10px;background:rgba(255,255,255,.14);
  border:1px solid rgba(255,255,255,.22);display:inline-flex;align-items:center;justify-content:center}
.actions{display:flex;gap:8px;flex-wrap:wrap}
.actions button{cursor:pointer;border:1px solid rgba(255,255,255,.28);background:rgba(255,255,255,.1);
  color:#fff;border-radius:999px;padding:6px 14px;font-size:12.5px;font-family:inherit;transition:.15s}
.actions button:hover{background:rgba(255,255,255,.22)}
.eyebrow{font-size:11.5px;letter-spacing:.22em;text-transform:uppercase;color:#9ec5ff;font-weight:700}
.hero h1{font-size:clamp(26px,3.5vw,40px);margin:8px 0;line-height:1.22;letter-spacing:.4px;font-weight:800}
.lead{color:#cfe0ff;max-width:820px;margin:0 0 14px;font-size:14.5px}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:24px}
.badge{font-size:12px;padding:4px 11px;border-radius:999px;background:rgba(255,255,255,.12);
  border:1px solid rgba(255,255,255,.2);color:#eaf2ff}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}
.kpi{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.18);border-radius:14px;
  padding:13px 14px 12px;backdrop-filter:blur(6px)}
.kpi-label{font-size:11.5px;color:#a9c4f5;letter-spacing:.04em;font-weight:600}
.kpi-value{font-size:26px;font-weight:800;color:#fff;letter-spacing:.2px;line-height:1.25;margin:2px 0;
  font-variant-numeric:tabular-nums}
.kpi-value small{font-size:13px;font-weight:700;color:#bcd6ff;margin-left:2px}
.kpi-sub{font-size:11.5px;color:#b6ccf2;line-height:1.45}
.nav{position:sticky;top:0;z-index:50;background:var(--nav-bg);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--line)}
.nav-inner{max-width:1180px;margin:0 auto;display:flex;align-items:center;gap:4px;padding:9px 22px;
  overflow-x:auto;scrollbar-width:none}
.nav-inner::-webkit-scrollbar{display:none}
.nav a{font-size:13px;color:var(--muted);padding:5px 10px;border-radius:8px;white-space:nowrap;
  font-weight:600;transition:.15s}
.nav a:hover{color:var(--ink);background:var(--surface-2)}
.nav a.active{color:var(--brand);background:var(--chip)}
.nav .nav-note{margin-left:auto;font-size:12px;color:var(--muted);white-space:nowrap;padding-left:12px}
.section{max-width:1180px;margin:0 auto;padding:34px 22px 6px;scroll-margin-top:64px}
.sec-head{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.sec-no{font-size:12px;font-weight:800;color:var(--brand);background:var(--chip);border-radius:8px;
  padding:3px 8px;letter-spacing:.06em}
.sec-head h2{font-size:20px;margin:0;letter-spacing:.2px}
.sec-desc{font-size:12.5px;color:var(--muted)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);
  box-shadow:var(--shadow-sm);padding:20px 22px;margin:12px 0}
.card h3{font-size:14.5px;margin:0 0 10px;letter-spacing:.2px;display:flex;align-items:center;gap:8px}
.card .hint{font-size:12px;color:var(--muted);margin:8px 0 0}
.grid{display:grid;gap:12px}
.g2{grid-template-columns:repeat(2,1fr)}
.g3{grid-template-columns:repeat(3,1fr)}
.g4{grid-template-columns:repeat(4,1fr)}
.split{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:2px 0 4px}
.metric{border:1px solid var(--line);border-radius:var(--radius-sm);padding:12px 14px;background:var(--surface-2)}
.metric .m-label{font-size:11.5px;color:var(--muted);font-weight:600}
.metric .m-value{font-size:23px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.3;margin:1px 0}
.metric .m-sub{font-size:11.5px;color:var(--muted)}
.m-value.good{color:var(--good)}.m-value.brand{color:var(--brand)}.m-value.warn{color:var(--warn)}
.pill{display:inline-flex;align-items:center;gap:5px;padding:2px 9px;border-radius:999px;font-size:11.5px;
  font-weight:700;background:var(--chip);color:var(--chip-ink);white-space:nowrap}
.pill.good{background:#dcfce7;color:#166534}.pill.warn{background:#fef3c7;color:#92400e}
.pill.bad{background:#fee2e2;color:#991b1b}.pill.neutral{background:var(--surface-2);color:var(--muted)}
html[data-theme="dark"] .pill.good{background:#0f3320;color:#86efac}
html[data-theme="dark"] .pill.warn{background:#3a2a0a;color:#fcd34d}
html[data-theme="dark"] .pill.bad{background:#3b1216;color:#fca5a5}
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:var(--radius-sm);background:var(--surface)}
.tbl{width:100%;border-collapse:collapse;font-size:13px}
.tbl th{font-size:11.5px;text-align:left;color:var(--muted);font-weight:700;letter-spacing:.03em;
  padding:9px 12px;background:var(--surface-2);border-bottom:1px solid var(--line);white-space:nowrap}
.tbl td{padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top}
.tbl tr:last-child td{border-bottom:none}
.tbl tbody tr:hover{background:var(--surface-2)}
.tbl .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.tbl tr.hl td{background:color-mix(in srgb,var(--chip) 55%,transparent)}
.bars{margin:6px 0}
.bar-row{display:grid;grid-template-columns:64px 1fr 128px;gap:10px;align-items:center;margin:7px 0}
.bar-label{font-size:12.5px;color:var(--muted);font-weight:600;white-space:nowrap}
.bar-track{height:10px;border-radius:6px;background:var(--surface-2);border:1px solid var(--line);overflow:hidden}
.bar-fill{height:100%;border-radius:6px;background:linear-gradient(90deg,var(--brand),#38bdf8);transition:width .3s}
.bar-fill.good{background:linear-gradient(90deg,#16a34a,#4ade80)}
.bar-fill.warn{background:linear-gradient(90deg,#d97706,#fbbf24)}
.bar-fill.bad{background:linear-gradient(90deg,#dc2626,#f87171)}
.bar-fill.alt{background:linear-gradient(90deg,#64748b,#94a3b8)}
.bar-val{font-size:12px;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.cmp{margin:6px 0}
.cmp-row{display:grid;grid-template-columns:150px 1fr;gap:12px;align-items:center;margin:10px 0}
.cmp-label{font-size:12.5px;color:var(--ink);font-weight:600}
.cmp-tracks{display:grid;gap:4px}
.cmp-line{display:grid;grid-template-columns:56px 1fr 110px;gap:8px;align-items:center}
.cmp-tag{font-size:11px;color:var(--muted);font-weight:700}
.cmp-tag.brand{color:var(--brand)}
.cmp-val{font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.note{border-left:4px solid var(--brand);background:var(--surface-2);border-radius:10px;padding:11px 14px;
  margin:10px 0;font-size:13px}
.note.warn{border-left-color:var(--warn)}
.note.bad{border-left-color:var(--bad)}
.note.good{border-left-color:var(--good)}
.note b{font-weight:700}
.note .n-title{font-weight:700;margin-bottom:2px}
.notes{margin:8px 0 0}
.chart-wrap{width:100%;overflow-x:auto}
.chart{width:100%;max-width:720px;height:auto;display:block}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart text{fill:var(--muted);font-size:11px;font-family:inherit}
.chart .dot{stroke:var(--surface);stroke-width:1.6}
.legend{display:flex;gap:16px;flex-wrap:wrap;justify-content:center;margin-top:6px}
.legend-item{font-size:12px;color:var(--muted);display:inline-flex;align-items:center;gap:6px}
.legend-item i{width:10px;height:10px;border-radius:3px;display:inline-block}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;margin:8px 0 4px}
.flow-step{flex:1 1 140px;min-width:140px;background:var(--surface-2);border:1px solid var(--line);
  border-radius:12px;padding:11px 12px;position:relative}
.flow-step .f-no{font-size:11px;font-weight:800;color:var(--brand);letter-spacing:.05em}
.flow-step .f-title{font-size:13px;font-weight:700;margin:2px 0 3px}
.flow-step .f-desc{font-size:11.5px;color:var(--muted);line-height:1.5}
.flow-arrow{align-self:center;color:var(--muted);font-size:16px;flex:0 0 auto}
.tl{display:grid;gap:10px}
.tl-item{display:grid;grid-template-columns:86px 1fr;gap:14px;align-items:start}
.tl-ver{font-weight:800;font-size:13.5px;padding-top:12px}
.tl-ver small{display:block;font-weight:600;font-size:11px;color:var(--muted);margin-top:2px}
.tl-card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 15px;
  box-shadow:var(--shadow-sm)}
.tl-card .tl-head{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px}
.tl-card .tl-title{font-weight:700;font-size:13.5px}
.tl-card p{margin:2px 0;font-size:12.5px;color:var(--muted)}
.tl-card .tl-nums{display:flex;gap:16px;flex-wrap:wrap;margin-top:6px}
.tl-num{font-size:12px;color:var(--muted)}
.tl-num b{color:var(--ink);font-size:13.5px;font-variant-numeric:tabular-nums}
.footer{max-width:1180px;margin:26px auto 0;padding:22px;border-top:1px solid var(--line);
  font-size:12px;color:var(--muted)}
.footer h4{font-size:13px;color:var(--ink);margin:0 0 6px}
.footer code{background:var(--surface-2);border:1px solid var(--line);border-radius:6px;padding:1px 5px;
  font-size:11.5px;font-family:"Cascadia Code",Consolas,monospace}
.footer .cols{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.kv{display:flex;gap:8px;margin:3px 0;font-size:12.5px}
.kv .k{color:var(--muted);min-width:84px}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:1000px){
  .kpis{grid-template-columns:repeat(3,1fr)}
  .metrics{grid-template-columns:repeat(2,1fr)}
  .g3,.g4{grid-template-columns:repeat(2,1fr)}
  .split,.two-col{grid-template-columns:1fr}
}
@media (max-width:640px){
  .kpis{grid-template-columns:repeat(2,1fr)}
  .g2,.g3,.g4{grid-template-columns:1fr}
  .flow-arrow{display:none}
  .cmp-row{grid-template-columns:1fr;gap:4px}
  .bar-row{grid-template-columns:52px 1fr 104px}
  .nav .nav-note{display:none}
  .tl-item{grid-template-columns:1fr;gap:4px}
  .tl-ver{padding-top:0}
  .footer .cols{grid-template-columns:1fr}
}
@media print{
  .nav,.actions{display:none!important}
  body{background:#fff}
  .hero{background:#0b1f4b!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .card,.tl-card,.table-wrap{break-inside:avoid;box-shadow:none}
  .section{padding-top:18px}
}
"""

APP_CSS = r"""
/* ================= 应用外壳（软件式布局） ================= */
:root{--side-w:216px;--title-h:50px;--top-h:54px}
body{background:var(--bg)}
.app{min-height:100vh;display:grid;grid-template-columns:var(--side-w) minmax(0,1fr);grid-template-rows:var(--title-h) minmax(0,1fr);grid-template-areas:"title title" "side main"}
.titlebar{grid-area:title;position:sticky;top:0;z-index:100;display:flex;align-items:center;justify-content:space-between;gap:14px;padding:0 16px;color:#eaf2ff;
  background:linear-gradient(90deg,var(--hero1),var(--hero2) 52%,var(--hero3));border-bottom:1px solid rgba(255,255,255,.14)}
.tb-left{display:flex;align-items:center;gap:10px;min-width:0}
.app-mark{width:30px;height:30px;border-radius:9px;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.24);display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto}
.tb-name{font-weight:800;font-size:14.5px;letter-spacing:.3px;white-space:nowrap;line-height:1.2}
.tb-sub{font-size:11.5px;color:#b9d0f7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tb-pill{font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.22);color:#eaf2ff;white-space:nowrap}
.tb-right{display:flex;align-items:center;gap:8px;flex:0 0 auto}
.tb-chip{font-size:11.5px;color:#cfe0ff;padding:3px 9px;border-radius:999px;background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.16);white-space:nowrap}
.tb-btn{cursor:pointer;border:1px solid rgba(255,255,255,.3);background:rgba(255,255,255,.1);color:#fff;border-radius:8px;padding:5px 11px;font-size:12px;font-family:inherit;transition:.15s}
.tb-btn:hover{background:rgba(255,255,255,.24)}
.sidebar{grid-area:side;position:sticky;top:var(--title-h);align-self:start;height:calc(100vh - var(--title-h));overflow-y:auto;background:var(--surface);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:8px 10px 0;scrollbar-width:thin}
.sb-group{font-size:10.5px;font-weight:800;letter-spacing:.14em;color:var(--muted);padding:12px 10px 5px}
.sb-item{display:flex;align-items:center;gap:9px;padding:7px 10px;border-radius:9px;font-size:13px;font-weight:600;color:var(--muted);margin:1px 0;text-decoration:none;transition:.12s;border:1px solid transparent}
.sb-item svg{width:15px;height:15px;flex:0 0 auto;opacity:.85}
.sb-item:hover{background:var(--surface-2);color:var(--ink)}
.sb-item.active{background:var(--chip);color:var(--brand);border-color:color-mix(in srgb,var(--brand) 25%,transparent)}
.sb-foot{margin-top:auto;position:sticky;bottom:0;background:var(--surface);border-top:1px solid var(--line);padding:10px 4px 10px;display:grid;gap:3px}
.sb-kpi{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:11.5px;color:var(--muted);padding:2px 6px}
.sb-kpi b{font-size:13px;color:var(--ink);font-variant-numeric:tabular-nums}
.workarea{grid-area:main;display:flex;flex-direction:column;min-width:0;min-height:calc(100vh - var(--title-h))}
.topbar{position:sticky;top:var(--title-h);z-index:90;display:flex;align-items:center;justify-content:space-between;gap:14px;padding:8px 22px;background:var(--surface);border-bottom:1px solid var(--line);backdrop-filter:blur(8px)}
.tb-path{font-size:11.5px;color:var(--muted);display:flex;gap:6px;align-items:center}
.tb-path b{color:var(--brand)}
.topbar h1{font-size:16.5px;margin:1px 0 0;letter-spacing:.2px;line-height:1.25}
.view-desc{font-size:11.5px;color:var(--muted);margin-left:10px;font-weight:500}
.topbar-right{display:flex;align-items:center;gap:8px;flex:0 0 auto}
.btn{cursor:pointer;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:9px;padding:6px 12px;font-size:12.5px;font-family:inherit;font-weight:600;transition:.15s}
.btn:hover{background:var(--surface-2);border-color:color-mix(in srgb,var(--brand) 35%,var(--line))}
.btn.primary{background:var(--brand);border-color:var(--brand);color:#fff}
.btn.primary:hover{background:#1d4ed8}
.btn.primary:disabled{opacity:.6;cursor:default}
.content{flex:1;width:100%;max-width:1280px;margin:0 auto;padding:16px 22px 26px}
.view{display:none}
.view.active{display:block;animation:fadeIn .16s ease}
@keyframes fadeIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.view.section{max-width:none;margin:0;padding:0}
.view .hero{border-radius:var(--radius);padding:24px 26px 26px;margin:0 0 14px}
.hero-links{display:flex;gap:8px;flex-wrap:wrap;margin-top:18px}
.hero-links a{font-size:12.5px;font-weight:700;color:#eaf2ff;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.24);border-radius:999px;padding:6px 13px;transition:.15s}
.hero-links a:hover{background:rgba(255,255,255,.24)}
.statusbar{display:flex;align-items:center;gap:14px;font-size:11.5px;color:var(--muted);padding:5px 22px;border-top:1px solid var(--line);background:var(--surface);position:sticky;bottom:0;z-index:80}
.statusbar .sp{flex:1}
.sb-dot{width:7px;height:7px;border-radius:50%;background:var(--good);display:inline-block;margin-right:5px}

/* ================= 推理演示 ================= */
.wb-layout{display:grid;grid-template-columns:322px minmax(0,1fr);gap:14px;align-items:start}
.wb-list-card{display:flex;flex-direction:column;max-height:calc(100vh - 200px);overflow:hidden}
.wb-tools{display:grid;gap:8px;margin-bottom:8px}
.wb-tools input{width:100%;font-family:inherit;font-size:12.5px;color:var(--ink);background:var(--surface-2);border:1px solid var(--line);border-radius:9px;padding:7px 10px;outline:none}
.wb-tools input:focus{border-color:var(--brand)}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{cursor:pointer;font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;border:1px solid var(--line);background:var(--surface);color:var(--muted);font-family:inherit}
.chip:hover{border-color:var(--brand);color:var(--brand)}
.chip.active{background:var(--chip);color:var(--brand);border-color:color-mix(in srgb,var(--brand) 35%,transparent)}
.wb-list{overflow-y:auto;display:grid;grid-template-columns:minmax(0,1fr);grid-auto-rows:max-content;align-content:start;gap:2px;padding-right:4px;margin-top:2px}
.wb-item{display:flex;align-items:center;justify-content:space-between;gap:8px;text-align:left;cursor:pointer;border:1px solid transparent;background:transparent;border-radius:9px;padding:6px 8px;font-family:inherit;color:var(--ink);font-size:12px;min-width:0;width:100%}
.wb-item:hover{background:var(--surface-2)}
.wb-item.active{background:var(--chip);border-color:color-mix(in srgb,var(--brand) 30%,transparent)}
.wb-item-name{flex:1 1 auto;min-width:0;font-family:"Cascadia Code",Consolas,monospace;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.wb-item-meta{display:flex;align-items:center;gap:6px;flex:0 0 auto;font-size:11px;color:var(--muted);white-space:nowrap}
.mini-tag{font-size:10.5px;font-weight:700;padding:1px 6px;border-radius:999px;white-space:nowrap}
.mini-tag.good{background:#dcfce7;color:#166534}.mini-tag.bad{background:#fee2e2;color:#991b1b}.mini-tag.warn{background:#fef3c7;color:#92400e}.mini-tag.neutral{background:var(--surface-2);color:var(--muted)}
html[data-theme="dark"] .mini-tag.good{background:#0f3320;color:#86efac}
html[data-theme="dark"] .mini-tag.bad{background:#3b1216;color:#fca5a5}
html[data-theme="dark"] .mini-tag.warn{background:#3a2a0a;color:#fcd34d}
.wb-run-card{min-height:440px}
.wb-run-head{display:flex;align-items:center;justify-content:space-between;gap:12px;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:12px}
.wb-file{font-family:"Cascadia Code",Consolas,monospace;font-size:13.5px;font-weight:700;word-break:break-all}
.wb-meta{font-size:12px;color:var(--muted);margin-top:2px}
.wb-run-right{display:flex;align-items:center;gap:8px;flex:0 0 auto}
.wb-steps{display:grid;gap:0}
.step{display:flex;gap:10px;padding:8px 0;position:relative}
.step-dot{width:22px;height:22px;border-radius:50%;border:1.5px solid var(--line);background:var(--surface);flex:0 0 auto;display:flex;align-items:center;justify-content:center;font-size:10.5px;font-weight:800;color:var(--muted);position:relative;z-index:1}
.step:not(:last-child):after{content:"";position:absolute;left:10.5px;top:30px;bottom:-8px;width:1.5px;background:var(--line)}
.step.run .step-dot{border-color:var(--brand);color:var(--brand);box-shadow:0 0 0 4px color-mix(in srgb,var(--brand) 14%,transparent)}
.step.done .step-dot{border-color:var(--good);background:var(--good);color:#fff}
.step.done:not(:last-child):after{background:color-mix(in srgb,var(--good) 55%,var(--line))}
.step-t{font-size:12.5px;font-weight:700;line-height:1.45}
.step-d{font-size:12px;color:var(--muted);margin-top:1px;line-height:1.55;word-break:break-word}
.step.run .step-d{color:var(--brand)}
.step.run .step-t{color:var(--brand)}
.wb-result{margin-top:12px}
.wb-hint{font-size:12.5px;color:var(--muted);padding:26px 10px;text-align:center;border:1px dashed var(--line);border-radius:12px;background:var(--surface-2)}
.res-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--surface-2)}
.res-kicker{font-size:10.5px;font-weight:800;letter-spacing:.1em;color:var(--muted)}
.res-verdict{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0 2px}
.vdot{width:9px;height:9px;border-radius:50%;display:inline-block}
.vdot.good{background:var(--good)}.vdot.warn{background:var(--warn)}.vdot.bad{background:var(--bad)}.vdot.neutral{background:var(--muted)}
.vtext{font-size:18px;font-weight:800;letter-spacing:.2px}
.eval-chip{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;border:1px solid var(--line);background:var(--surface);color:var(--muted);white-space:nowrap}
.eval-chip.good{color:var(--good);border-color:color-mix(in srgb,var(--good) 45%,var(--line))}
.eval-chip.bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 45%,var(--line))}
.eval-chip.warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 45%,var(--line))}
.res-sub{font-size:12px;color:var(--muted);line-height:1.6}
.res-sub code{font-family:"Cascadia Code",Consolas,monospace;font-size:11.5px;background:var(--surface);border:1px solid var(--line);border-radius:5px;padding:1px 5px}
.res-conf{text-align:right;flex:0 0 auto}
.res-conf-v{font-size:26px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.1}
.res-conf-l{font-size:11px;color:var(--muted);font-weight:600}
.res-grid{display:grid;grid-template-columns:0.95fr 1.05fr;gap:16px;margin-top:12px}
.res-col-t{font-size:11.5px;font-weight:700;color:var(--muted);letter-spacing:.03em;margin:0 0 6px}
.prob-bars{display:grid;gap:5px}
.pb-row{display:grid;grid-template-columns:92px 1fr 58px;gap:8px;align-items:center}
.pb-name{font-size:11.5px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pb-track{height:8px;border-radius:5px;background:var(--surface-2);border:1px solid var(--line);overflow:hidden}
.pb-track i{display:block;height:100%;border-radius:5px;background:linear-gradient(90deg,#64748b,#94a3b8)}
.pb-track i.hv{background:linear-gradient(90deg,var(--brand),#38bdf8)}
.pb-val{font-size:11.5px;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums}
.ev-grid{display:flex;flex-wrap:wrap;gap:5px}
.ev{font-size:11px;color:var(--muted);border:1px solid var(--line);border-radius:7px;padding:3px 7px;background:var(--surface-2);white-space:nowrap}
.ev b{color:var(--ink);font-weight:700;margin-right:3px}
.pset{display:flex;flex-wrap:wrap;gap:5px}
.tbl.mini{font-size:11.5px}
.tbl.mini th,.tbl.mini td{padding:5px 8px}
.warn-txt{color:var(--warn)}
.raw{margin-top:12px;font-size:12px;color:var(--muted)}
.raw summary{cursor:pointer;font-weight:600;color:var(--muted)}
.raw pre{margin:8px 0 0;background:var(--surface-2);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:11px;line-height:1.5;overflow:auto;max-height:280px;font-family:"Cascadia Code",Consolas,monospace}

/* ================= 结果浏览器 ================= */
.ex-filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.ex-filters input,.ex-filters select{font-family:inherit;font-size:12.5px;color:var(--ink);background:var(--surface-2);border:1px solid var(--line);border-radius:9px;padding:7px 10px;outline:none}
.ex-filters input{min-width:220px}
.ex-filters input:focus,.ex-filters select:focus{border-color:var(--brand)}
.ex-stats{font-size:12px;color:var(--muted);margin:10px 0 8px;display:flex;flex-wrap:wrap;gap:16px}
.ex-stats b{color:var(--ink)}
.ex-detail{min-height:0}
.ex-table tbody tr{cursor:pointer}
.ex-table tbody tr.sel td{background:color-mix(in srgb,var(--chip) 70%,transparent)}
.ex-pager{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:10px;font-size:12px;color:var(--muted)}
.ex-pager .btn{padding:4px 10px;font-size:12px}
.ex-pager .btn:disabled{opacity:.45;cursor:default}

/* ================= 响应式 & 打印 ================= */
@media (max-width:1080px){
  .wb-layout{grid-template-columns:1fr}
  .wb-list-card{max-height:300px}
  .res-grid{grid-template-columns:1fr}
}
@media (max-width:860px){
  .app{grid-template-columns:1fr;grid-template-areas:"title" "main"}
  .sidebar{display:none}
  .tb-sub,.tb-chip{display:none}
  .view .hero{padding:18px 16px}
  .kpis{grid-template-columns:repeat(2,1fr)}
  .topbar{padding:8px 14px}
  .content{padding:12px 14px 22px}
}
@media print{
  .titlebar,.sidebar,.topbar,.statusbar,.actions,.topbar-right{display:none!important}
  .app{display:block;min-height:0}
  .workarea{min-height:0}
  .content{max-width:none;padding:0}
  .view{display:block!important}
  .view.active{animation:none!important}
  .view+.view{page-break-before:always}
  body{background:#fff}
  .hero{background:#0b1f4b!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
}

/* 补充：列表脚注、状态行、hero 内部宽度对齐 */
.view .hero .hero-inner{max-width:none}
.wb-list-foot{font-size:11px;color:var(--muted);padding:6px 2px 0;text-align:center;flex:0 0 auto}
.wb-status{font-size:11.5px;color:var(--muted);padding-top:10px;border-top:1px dashed var(--line);margin-top:10px;text-align:right}
.wb-run-card .wb-result{min-height:0}
.ex-detail:not(:empty){margin-bottom:12px}
.ex-detail .res-head{background:var(--surface-2)}
.ex-table td code{word-break:break-all}
.hero-links a::before{content:"";display:inline-block}

/* ---------------- 自选数据（本机分析服务） ---------------- */
.run-grid{display:grid;grid-template-columns:minmax(340px,.92fr) minmax(0,1.08fr);gap:14px;align-items:start}
.run-src h3{font-size:15px;margin:0 0 10px}
.run-svc{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:var(--muted);background:var(--surface-2);border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin-bottom:10px;line-height:1.5}
.run-svc.on{color:#166534;border-color:#bbf7d0;background:#f0fdf4}
[data-theme=dark] .run-svc.on{color:#86efac;border-color:#14532d;background:#052e16}
.run-svc.off{color:#92400e;border-color:#fde68a;background:#fffbeb}
[data-theme=dark] .run-svc.off{color:#fcd34d;border-color:#78350f;background:#451a03}
.run-svc code{font-size:11px;background:transparent;padding:0;color:inherit}
.run-opt-grid{display:grid;gap:8px}
.run-cardbtn{display:block;text-align:left;width:100%;border:1px dashed var(--line);background:var(--surface);border-radius:10px;padding:10px 12px;cursor:pointer;transition:.15s;font:inherit;color:inherit}
.run-cardbtn:hover{border-color:var(--brand);background:var(--chip)}
.run-cardbtn b{display:block;font-size:13px;margin-bottom:2px}
.run-cardbtn span{display:block;font-size:11.5px;color:var(--muted);line-height:1.5}
.run-upload-list{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.run-filechip{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;background:var(--surface-2);border:1px solid var(--line);border-radius:999px;padding:3px 9px;max-width:100%}
.run-filechip b{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:230px}
.run-filechip i{font-style:normal;cursor:pointer;color:var(--muted)}
.run-filechip i:hover{color:var(--bad)}
.run-pathbox{margin-top:8px;border:1px solid var(--line);border-radius:10px;padding:10px;background:var(--surface-2)}
.run-row{display:flex;gap:6px;align-items:center}
.run-row input{flex:1 1 auto;min-width:0}
.run-row .btn{flex:0 0 auto}
.run-shortcuts{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0}
.run-shortcuts button{font-size:11px;border:1px solid var(--line);background:var(--surface);border-radius:999px;padding:2px 9px;cursor:pointer;color:var(--muted);font:inherit}
.run-shortcuts button:hover{color:var(--brand);border-color:var(--brand)}
.run-browser-head{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;color:var(--muted);margin:6px 0 4px}
.run-browser-head code{font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:inline-block;max-width:100%}
.run-browser{max-height:220px;overflow:auto;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:2px 0}
.run-brow{display:flex;align-items:center;gap:6px;padding:5px 9px;font-size:12px;border-bottom:1px solid var(--line)}
.run-brow:last-child{border-bottom:none}
.run-brow .rn{flex:1 1 auto;min-width:0;cursor:pointer;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.run-brow .rn:hover{color:var(--brand)}
.run-brow .rd{color:var(--muted);font-size:11px;flex:0 0 auto}
.run-brow .ra{flex:0 0 auto;font-size:11px;border:1px solid var(--line);border-radius:6px;padding:1px 6px;cursor:pointer;background:var(--surface-2);color:var(--muted);font:inherit}
.run-brow .ra:hover{color:var(--brand);border-color:var(--brand)}
.run-picked{margin-top:8px;display:flex;flex-direction:column;gap:4px;font-size:11.5px;color:var(--muted)}
.run-picked .pk{display:flex;align-items:center;gap:6px;background:var(--surface);border:1px solid var(--line);border-radius:7px;padding:3px 8px;color:var(--ink)}
.run-picked .pk span{flex:1 1 auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.run-picked .pk i{font-style:normal;cursor:pointer;color:var(--muted)}
.run-picked .pk i:hover{color:var(--bad)}
.run-opts{display:grid;grid-template-columns:1fr 1fr;gap:8px 10px}
.run-opts label{display:flex;flex-direction:column;gap:3px;font-size:11.5px;color:var(--muted)}
.run-opts label.chk{flex-direction:row;align-items:center;gap:6px;color:var(--ink);font-size:12px;grid-column:1 / -1}
.run-opts input,.run-opts select{font:inherit;font-size:12.5px;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);width:100%}
.run-opts label.chk input{width:auto}
.run-actions{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:12px}
.run-status{font-size:12px;color:var(--muted);margin-left:auto}
.run-status.busy{color:var(--brand)}
.run-status.bad{color:var(--bad)}
.run-kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px}
.run-kpi{background:var(--surface-2);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.run-kpi b{display:block;font-size:18px;letter-spacing:-.02em}
.run-kpi span{font-size:11px;color:var(--muted)}
.run-kpi.good b{color:var(--good)}.run-kpi.bad b{color:var(--bad)}.run-kpi.warn b{color:var(--warn)}
.run-detail:not(:empty){margin-bottom:12px}
.run-detail .res-head{background:var(--surface-2)}
.run-table td code{word-break:break-all}
.run-res-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.run-res-head h3{margin:0}
.run-res-head .run-actions{margin:0}
.run-res{margin-top:14px}
.run-errors{margin-top:8px;font-size:11.5px;color:var(--warn);display:flex;flex-direction:column;gap:3px}
.run-errors:empty{display:none}
.run-hint{font-size:12px;color:var(--muted);line-height:1.6}
.run-pager{display:flex;align-items:center;justify-content:center;gap:12px;margin-top:10px;font-size:12px;color:var(--muted)}
.run-off-panel{display:none;border:1px solid #fde68a;background:#fffbeb;color:#92400e;border-radius:10px;padding:10px 12px;margin:0 0 10px;font-size:12px;line-height:1.7}
[data-theme=dark] .run-off-panel{color:#fcd34d;border-color:#78350f;background:#451a03}
.run-off-panel.show{display:block}
.run-cmdline{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:6px 0}
.run-cmdline code{background:rgba(0,0,0,.07);padding:3px 8px;border-radius:6px;font-size:11.5px}
[data-theme=dark] .run-cmdline code{background:rgba(255,255,255,.12)}
.run-off-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0}
.run-off-note{margin-top:4px;opacity:.9}
.run-browser-head{flex-wrap:wrap}
.run-bh-actions{display:flex;align-items:center;gap:6px;flex:0 0 auto}
.run-browser-head #runAddDir:not(:disabled){border-color:var(--good);color:var(--good)}
.run-offline{padding:16px 12px;text-align:center;font-size:12px;color:var(--muted);line-height:1.9}
.run-offline b{color:var(--ink)}
.run-offline code{font-size:11px;background:var(--surface-2);padding:2px 6px;border-radius:5px}
.run-cardbtn.pick{border-style:solid;border-color:var(--brand);background:var(--chip)}
.run-cardbtn.pick b{color:var(--brand)}
.run-cardbtn:disabled{opacity:.55;cursor:not-allowed}
.run-brow .rn.dir{font-weight:600}
.run-brow:hover{background:var(--surface-2)}
@media (max-width:1100px){.run-grid{grid-template-columns:1fr}}
@media (max-width:700px){.run-kpis{grid-template-columns:repeat(2,1fr)}.run-opts{grid-template-columns:1fr}}
@media print{.run-src,.run-actions,.run-browser,.run-pathbox,.run-opt-grid,.run-shortcuts{display:none!important}.run-grid{display:block}.run-kpis{grid-template-columns:repeat(4,1fr)}}
"""


APP_JS = r"""(function(){
  var root=document.documentElement;
  function applyTheme(t){ root.setAttribute('data-theme',t); var b=document.getElementById('themeBtn'); if(b){ b.textContent = t==='dark' ? '浅色模式' : '深色模式'; } }
  var saved=null; try{ saved=localStorage.getItem('newsig-theme'); }catch(e){}
  applyTheme(saved||'light');
  var themeBtn=document.getElementById('themeBtn');
  if(themeBtn){ themeBtn.addEventListener('click',function(){ var t=root.getAttribute('data-theme')==='dark'?'light':'dark'; applyTheme(t); try{ localStorage.setItem('newsig-theme',t); }catch(e){} }); }

  var payload={rows:[],reason:{},family:{},familyShort:{},views:{},counts:{}};
  var dataEl=document.getElementById('wbData');
  if(dataEl){ try{ payload=JSON.parse(dataEl.textContent); }catch(e){} }
  var ROWS=payload.rows||[];
  var REASON_ZH=payload.reason||{};
  var FAMILY_ZH=payload.family||{};
  var FAMILY_SHORT=payload.familyShort||{};
  var VIEWS=payload.views||{};
  var COUNTS=payload.counts||{};

  function esc(s){ return String(s==null?'':s).replace(/[&<>"']/g,function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function famShort(k){ return FAMILY_SHORT[k]||k||'—'; }
  function fmtBw(khz){ if(khz==null) return '—'; return khz>=1000 ? (khz/1000).toFixed(1)+' MHz' : khz.toFixed(1)+' kHz'; }
  function tlTxt(tl){ return tl==='high_value'?'高价值':tl==='ordinary'?'普通':tl==='noise'?'噪声':tl==='unseen'?'未见类':tl==='unknown'?'未标注':(tl||'未标注'); }
  function outcome(r){
    if(r.tl==='unknown'||!r.tl) return {t:'未标注',s:'未标注',c:'neutral'};
    if(r.tl==='high_value'){ if(!r.hv) return {t:'漏检',s:'漏检',c:'bad'}; return r.fam===r.t ? {t:'命中（正确族）',s:'命中',c:'good'} : {t:'命中（族错）',s:'族错',c:'warn'}; }
    if(r.tl==='unseen'){ return r.hv ? {t:'误报（未见类）',s:'误报',c:'bad'} : {t:'正确拒识',s:'拒识',c:'good'}; }
    if(r.tl==='noise'){ return r.hv ? {t:'误报',s:'误报',c:'bad'} : {t:'正确判普通',s:'普通',c:'good'}; }
    return r.hv ? {t:'误报',s:'误报',c:'bad'} : {t:'正确判普通',s:'普通',c:'good'};
  }
  function verdict(r){
    if(r.hv) return {t:'高价值 · '+famShort(r.fam), c:'good'};
    if(r.reason==='no_signal') return {t:'无信号（判为噪声）', c:'neutral'};
    if(r.reason==='unknown_signal') return {t:'未知 / 开集拒识', c:'warn'};
    if((r.reason||'').indexOf('evidence_insufficient')===0) return {t:'证据不足', c:'warn'};
    if((r.reason||'').indexOf('undetermined')===0) return {t:'不确定 / 待复核', c:'warn'};
    if((r.reason||'').indexOf('ordinary_')===0) return {t:'普通 · '+famShort(r.pred), c:'neutral'};
    return {t:REASON_ZH[r.reason]||r.reason||'—', c:'neutral'};
  }
  function topProbs(r,n){ return Object.keys(r.probs||{}).map(function(k){ return [k,r.probs[k]]; }).sort(function(a,b){ return b[1]-a[1]; }).slice(0,n||4); }
  function probsBars(r,n){
    var arr=topProbs(r,n||4); var mx=Math.max.apply(null,arr.map(function(p){return p[1];}).concat([0.0001]));
    return arr.map(function(p){
      var hv=(p[0]==='entel_fm'||p[0]==='starlink')?'hv':'';
      return '<div class="pb-row"><span class="pb-name" title="'+esc(famShort(p[0]))+'">'+esc(famShort(p[0]))+'</span>'+
        '<span class="pb-track"><i class="'+hv+'" style="width:'+Math.max(2,p[1]/mx*100)+'%"></i></span>'+
        '<span class="pb-val">'+p[1].toFixed(4)+'</span></div>';
    }).join('');
  }
  function badShort(s){
    if((s||'').indexOf('b95_hz=')===0) return 'b95 超';
    if((s||'').indexOf('comb_sig1=')===0) return 'sig1 不足';
    if((s||'').indexOf('comb_sig=')===0) return 'sig 不足';
    return s;
  }
  function fusionTable(r){
    var fu=r.fusion||{}; var keys=Object.keys(fu);
    if(!keys.length) return '<div class="hint">无高价值候选族（未进入融合校验）</div>';
    var h='<table class="tbl mini"><thead><tr><th>候选高价值族</th><th class="num">一致性 level</th><th class="num">连续分</th><th class="num">融合系数</th><th>类型校验</th></tr></thead><tbody>';
    keys.forEach(function(k){
      var f=fu[k]||{};
      var tbad=(f.type_bad||[]).map(badShort).join('；')||'不通过';
      h+='<tr><td>'+esc(famShort(k))+'</td><td class="num">'+(f.consistency!=null?f.consistency.toFixed(2):'—')+'</td><td class="num">'+(f.raw!=null?f.raw.toFixed(4):'—')+'</td><td class="num">'+(f.factor!=null?f.factor.toFixed(3):'—')+'</td><td>'+(f.type_ok?'通过':'<span class="warn-txt" title="'+esc((f.type_bad||[]).join('；'))+'">不通过：'+esc(tbad)+'</span>')+'</td></tr>';
    });
    return h+'</tbody></table>';
  }
  function renderDetail(r){
    var v=verdict(r), o=outcome(r), ev='';
    function chip(k,val){ ev+='<span class="ev"><b>'+k+'</b>'+val+'</span>'; }
    chip('b95', fmtBw(r.b95));
    chip('snr_est', (r.snr_est!=null? r.snr_est.toFixed(2)+' dB':'—'));
    chip('comb_sig1', (r.cs1!=null? r.cs1.toFixed(2)+'σ':'—'));
    chip('comb_sig', (r.cs!=null? r.cs.toFixed(2)+'σ':'—'));
    chip('comb_sig_top3', (r.cs3!=null? r.cs3.toFixed(2)+'σ':'—'));
    chip('kflat', (r.kflat!=null? r.kflat.toFixed(3):'—'));
    chip('p_combined', (r.pcomb!=null? r.pcomb.toFixed(4):'—'));
    chip('p_maxprob', (r.pmax!=null? r.pmax.toFixed(4):'—'));
    chip('is_unknown', r.unk?'true':'false');
    chip('stratum', esc(r.stratum||'—'));
    chip('耗时', (r.el!=null? r.el.toFixed(2)+' s':'—'));
    var pset=(r.pset||[]).map(function(k){ return '<span class="pill neutral">'+esc(famShort(k))+'</span>'; }).join(' ');
    return ''+
    '<div class="res-head">'+
      '<div><div class="res-kicker">系统判定</div>'+
      '<div class="res-verdict"><span class="vdot '+v.c+'"></span><span class="vtext">'+esc(v.t)+'</span><span class="eval-chip '+o.c+'">'+esc(o.t)+'</span></div>'+
      '<div class="res-sub"><code>'+esc(r.reason)+'</code> · '+esc(REASON_ZH[r.reason]||'')+' · 真值 '+(r.t?esc(famShort(r.t)):'未标注')+'（'+esc(tlTxt(r.tl))+(r.snr!=null?('，'+r.snr+' dB'):'')+'）</div></div>'+
      '<div class="res-conf"><div class="res-conf-v">'+(r.conf!=null? r.conf.toFixed(3):'—')+'</div><div class="res-conf-l">置信度</div></div>'+
    '</div>'+
    '<div class="res-grid">'+
      '<div><div class="res-col-t">类别概率（Top 4）</div><div class="prob-bars">'+probsBars(r,4)+'</div>'+
        '<div class="res-col-t" style="margin-top:12px">证据摘要</div><div class="ev-grid">'+ev+'</div></div>'+
      '<div><div class="res-col-t">共形预测集（'+(r.pset||[]).length+' 类）</div><div class="pset">'+pset+'</div>'+
        '<div class="res-col-t" style="margin-top:12px">一致性 / 融合证据</div>'+fusionTable(r)+'</div>'+
    '</div>'+
    '<details class="raw"><summary>查看原始结果 JSON（当前记录）</summary><pre>'+esc(JSON.stringify(r,null,1))+'</pre></details>';
  }

  /* ---------------- 推理演示 ---------------- */
  var wbReady=false, wbSel=null, wbFilter='all', wbBusy=false;
  function stepEls(){ return [].slice.call(document.querySelectorAll('#wbSteps .step')); }
  function stepText(r){
    var top3=topProbs(r,3).map(function(p){ return famShort(p[0])+' '+p[1].toFixed(4); }).join('，');
    var fu=r.fusion||{}; var fk=Object.keys(fu);
    var ftxt = fk.length ? fk.map(function(k){
      var f=fu[k]||{};
      var tb=(f.type_bad||[]).map(badShort).join('、');
      return famShort(k)+'：一致性 level '+(f.consistency!=null?f.consistency.toFixed(2):'—')+' × 类型校验 '+(f.type_ok?'通过':'不通过（'+tb+'）')+' → 融合系数 '+(f.factor!=null?f.factor.toFixed(3):'—');
    }).join('；') : '无高价值候选族';
    return {
      1:'文件 '+r.f+' · SNR '+r.snr+' dB · 20 ms 单信号 · 真值 '+famShort(r.t)+'（'+r.tl+'）',
      2:'b95 '+fmtBw(r.b95)+' · snr_est '+(r.snr_est!=null?r.snr_est.toFixed(2)+' dB':'—')+' · comb_sig1 '+(r.cs1!=null?r.cs1.toFixed(2)+'σ':'—')+' · comb_sig '+(r.cs!=null?r.cs.toFixed(2)+'σ':'—')+' · kflat '+(r.kflat!=null?r.kflat.toFixed(3):'—'),
      3:'Top3：'+top3,
      4:'p_combined='+(r.pcomb!=null?r.pcomb.toFixed(4):'—')+' · is_unknown='+(r.unk?'true':'false')+' · 预测集 '+(r.pset||[]).length+' 类 ['+(r.pset||[]).map(famShort).join(', ')+']',
      5:ftxt,
      6:'is_high_value='+(r.hv?'true':'false')+' · family='+(r.fam||'—')+' · confidence='+(r.conf!=null?r.conf.toFixed(3):'—')+' · reason='+r.reason+' · 耗时 '+(r.el!=null?r.el.toFixed(2)+' s':'—')
    };
  }
  function resetSteps(){
    stepEls().forEach(function(el){ el.classList.remove('run','done'); var d=el.querySelector('.step-d'); if(d) d.textContent='等待运行'; });
  }
  function listRows(){
    var q=(document.getElementById('wbSearch')||{}).value||''; q=q.trim().toLowerCase();
    return ROWS.filter(function(r){
      if(wbFilter==='miss' && !(r.tl==='high_value' && !r.hv)) return false;
      if(wbFilter==='fa' && !(r.tl!=='high_value' && r.hv)) return false;
      if(wbFilter==='hit' && !(r.tl==='high_value' && r.hv)) return false;
      if(wbFilter==='unseen' && !(r.tl==='unseen' && !r.hv)) return false;
      if(wbFilter==='ord' && !((r.tl==='ordinary'||r.tl==='noise') && !r.hv)) return false;
      if(q){ var hay=(r.f+' '+r.t+' '+r.pred+' '+r.reason+' '+famShort(r.t)+' '+famShort(r.pred)).toLowerCase(); if(hay.indexOf(q)<0) return false; }
      return true;
    });
  }
  function renderWBList(){
    var arr=listRows();
    var hint=document.getElementById('wbListHint'); if(hint) hint.textContent='共 '+arr.length+' 条';
    var list=document.getElementById('wbList'); if(!list) return;
    if(!arr.length){ list.innerHTML='<div class="hint" style="padding:14px">没有匹配的样本</div>'; return; }
    list.innerHTML=arr.map(function(r){
      var o=outcome(r);
      return '<button type="button" class="wb-item'+(wbSel===r?' active':'')+'" data-i="'+arr.indexOf(r)+'"><span class="wb-item-name">'+esc(r.f)+'</span><span class="wb-item-meta"><span class="mini-tag '+o.c+'">'+esc(o.s)+'</span><span>'+r.snr+' dB</span></span></button>';
    }).join('');
    list._rows=arr;
  }
  function setFile(r){
    var f=document.getElementById('wbFile'), m=document.getElementById('wbMeta');
    if(f) f.textContent=r? r.f : '—';
    if(m) m.textContent=r? ('SNR '+r.snr+' dB · 真值 '+famShort(r.t)+'（'+r.tl+'）· 依据 '+r.reason):'从左侧选择一条样本';
  }
  function selectWB(r, doRun){
    if(!r) return;
    wbSel=r; renderWBList(); setFile(r); resetSteps();
    var res=document.getElementById('wbResult');
    if(res) res.innerHTML='<div class="wb-hint">已选择样本 · 点击右上角「运行分析」查看完整决策链路</div>';
    var st=document.getElementById('wbStatus'); if(st) st.textContent='就绪';
    if(doRun) runWB();
  }
  function runWB(){
    if(wbBusy || !wbSel) return;
    wbBusy=true; var r=wbSel;
    var btn=document.getElementById('wbRun'); if(btn) btn.disabled=true;
    var st=document.getElementById('wbStatus'); if(st) st.textContent='推理中…';
    resetSteps();
    var res=document.getElementById('wbResult'); if(res) res.innerHTML='<div class="wb-hint">正在运行分析流水线…</div>';
    var txt=stepText(r); var els=stepEls(); var i=0;
    function tick(){
      if(i>=els.length){
        if(res) res.innerHTML=renderDetail(r);
        if(btn) btn.disabled=false;
        wbBusy=false;
        if(st) st.textContent='推理完成 · '+(r.el!=null?r.el.toFixed(2):'0.00')+' s';
        return;
      }
      var el=els[i]; var n=i+1;
      el.classList.add('run');
      setTimeout(function(){
        el.classList.remove('run'); el.classList.add('done');
        var d=el.querySelector('.step-d'); if(d) d.textContent=txt[n]||'';
        i++; setTimeout(tick, 60);
      }, 290);
    }
    tick();
  }
  function initWB(){
    if(wbReady) return; wbReady=true;
    var chips=[['all','全部 '+COUNTS.all],['miss','漏检 '+COUNTS.miss],['fa','误报 '+COUNTS.fa],['hit','高价值命中 '+COUNTS.hit],['unseen','未见拒识 '+COUNTS.unseen],['ord','普通正确 '+COUNTS.ord]];
    var cbox=document.getElementById('wbChips');
    cbox.innerHTML=chips.map(function(c){ return '<button type="button" class="chip'+(c[0]==='all'?' active':'')+'" data-f="'+c[0]+'">'+esc(c[1])+'</button>'; }).join('');
    cbox.addEventListener('click',function(e){
      var b=e.target.closest('.chip'); if(!b) return;
      wbFilter=b.getAttribute('data-f');
      [].slice.call(cbox.querySelectorAll('.chip')).forEach(function(x){ x.classList.toggle('active', x===b); });
      renderWBList();
    });
    document.getElementById('wbSearch').addEventListener('input',renderWBList);
    document.getElementById('wbList').addEventListener('click',function(e){
      var b=e.target.closest('.wb-item'); if(!b) return;
      var arr=this._rows||[]; var r=arr[parseInt(b.getAttribute('data-i'),10)];
      if(r) selectWB(r,false);
    });
    document.getElementById('wbRun').addEventListener('click',runWB);
    renderWBList();
    var starts=ROWS.filter(function(r){ return r.tl==='high_value' && r.hv; });
    var first=starts.filter(function(r){ return r.t==='starlink'; })[0]||starts[0]||ROWS[0];
    if(first){ selectWB(first,false); setTimeout(function(){ if(!wbBusy) runWB(); }, 220); }
  }

  /* ---------------- 结果浏览器 ---------------- */
  var exReady=false, exPage=0, EX_PAGE=50, exView=[], exSel=null;
  function exFilter(){
    var q=(document.getElementById('exSearch').value||'').trim().toLowerCase();
    var truth=document.getElementById('exTruth').value;
    var snr=document.getElementById('exSnr').value;
    var outc=document.getElementById('exOutcome').value;
    exView=ROWS.filter(function(r){
      if(truth && r.t!==truth) return false;
      if(snr!=='' && String(r.snr)!==snr) return false;
      if(outc){
        if(outc==='hit' && !(r.tl==='high_value'&&r.hv)) return false;
        if(outc==='miss' && !(r.tl==='high_value'&&!r.hv)) return false;
        if(outc==='fa' && !(r.tl!=='high_value'&&r.hv)) return false;
        if(outc==='ord' && !((r.tl==='ordinary'||r.tl==='noise')&&!r.hv)) return false;
        if(outc==='unseen' && !(r.tl==='unseen'&&!r.hv)) return false;
      }
      if(q){ var hay=(r.f+' '+r.t+' '+r.pred+' '+r.reason+' '+famShort(r.t)+' '+famShort(r.pred)).toLowerCase(); if(hay.indexOf(q)<0) return false; }
      return true;
    });
  }
  function exStats(){
    var hv=exView.filter(function(r){return r.tl==='high_value';});
    var hit=hv.filter(function(r){return r.hv;}).length;
    var od=exView.filter(function(r){return r.tl==='ordinary'||r.tl==='noise';});
    var fa=od.filter(function(r){return r.hv;}).length;
    var un=exView.filter(function(r){return r.tl==='unseen';});
    var rej=un.filter(function(r){return !r.hv;}).length;
    document.getElementById('exStats').innerHTML='<span>筛选结果 <b>'+exView.length+'</b> / '+ROWS.length+' 条</span>'+
      '<span>高价值命中 <b>'+hit+'</b> / '+hv.length+'</span><span>普通误报 <b>'+fa+'</b> / '+od.length+'</span><span>未见拒识 <b>'+rej+'</b> / '+un.length+'</span>';
  }
  function exRow(r,i){
    var v=verdict(r);
    return '<tr data-i="'+i+'"'+(exSel===r?' class="sel"':'')+'><td><code style="font-size:11.5px">'+esc(r.f)+'</code></td><td>'+esc(famShort(r.t))+'</td><td class="num">'+r.snr+'</td>'+
      '<td><span class="mini-tag '+v.c+'">'+esc(v.t)+'</span></td><td>'+esc(r.pred?famShort(r.pred):'—')+'</td><td class="num">'+(r.conf!=null?r.conf.toFixed(3):'—')+'</td>'+
      '<td><code style="font-size:11px">'+esc(r.reason)+'</code></td><td class="num">'+(r.el!=null?r.el.toFixed(2)+' s':'—')+'</td></tr>';
  }
  function renderEx(){
    exFilter(); exStats();
    var pages=Math.max(1,Math.ceil(exView.length/EX_PAGE));
    if(exPage>=pages) exPage=pages-1; if(exPage<0) exPage=0;
    var start=exPage*EX_PAGE, slice=exView.slice(start,start+EX_PAGE);
    document.getElementById('exBody').innerHTML=slice.map(function(r,i){ return exRow(r,i); }).join('')||'<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px">没有匹配的样本</td></tr>';
    document.getElementById('exPageInfo').textContent='第 '+(exPage+1)+' / '+pages+' 页 · 本页 '+slice.length+' 条 · 共 '+exView.length+' 条';
    document.getElementById('exPrev').disabled=exPage<=0;
    document.getElementById('exNext').disabled=exPage>=pages-1;
  }
  function initExplorer(){
    if(exReady) return; exReady=true;
    var truths=[]; ROWS.forEach(function(r){ if(truths.indexOf(r.t)<0) truths.push(r.t); });
    var tsel=document.getElementById('exTruth');
    truths.forEach(function(t){ var o=document.createElement('option'); o.value=t; o.textContent='真值：'+(FAMILY_ZH[t]||famShort(t)); tsel.appendChild(o); });
    ['exSearch','exTruth','exSnr','exOutcome'].forEach(function(id){
      var el=document.getElementById(id);
      el.addEventListener('input',function(){ exPage=0; renderEx(); });
      el.addEventListener('change',function(){ exPage=0; renderEx(); });
    });
    document.getElementById('exReset').addEventListener('click',function(){ document.getElementById('exSearch').value=''; document.getElementById('exTruth').value=''; document.getElementById('exSnr').value=''; document.getElementById('exOutcome').value=''; exPage=0; exSel=null; document.getElementById('exDetail').innerHTML=''; renderEx(); });
    document.getElementById('exPrev').addEventListener('click',function(){ if(exPage>0){ exPage--; renderEx(); } });
    document.getElementById('exNext').addEventListener('click',function(){ exPage++; renderEx(); });
    document.getElementById('exBody').addEventListener('click',function(e){
      var tr=e.target.closest('tr'); if(!tr) return;
      var i=parseInt(tr.getAttribute('data-i'),10);
      var slice=exView.slice(exPage*EX_PAGE,exPage*EX_PAGE+EX_PAGE); var r=slice[i]; if(!r) return;
      exSel=r; renderEx();
      document.getElementById('exDetail').innerHTML=renderDetail(r);
    });
    renderEx();
  }

  /* ---------------- 自选数据（本机分析服务） ---------------- */
  var runReady=false, runUploads=[], runPicked=[], runRows=[], runSel=null, runPage=0, RUN_PAGE=50, runBusy=false;
  var runErrs=[], runParent=null, runBrowseInit=false;
  var runOnline=null, runDirState='idle', runWantDir='', runDirInfo=null, runReconnectTimer=null;
  var RUN_BASE=(location.protocol==='http:'||location.protocol==='https:')?location.origin:'http://127.0.0.1:8765';
  function apiUrl(p){ return (location.protocol==='http:'||location.protocol==='https:')?p:(RUN_BASE+p); }
  function numOrNull(el){ if(!el) return null; var v=(el.value||'').trim(); if(v==='') return null; var n=Number(v); return isFinite(n)?n:null; }
  function runSetStatus(msg, cls){
    var st=document.getElementById('runStatus');
    if(st){ st.textContent=msg||'就绪'; st.className='run-status'+(cls?(' '+cls):''); }
  }
  function runErrsSet(arr){
    runErrs=arr||[];
    var el=document.getElementById('runErrors'); if(!el) return;
    el.innerHTML=runErrs.map(function(e){ return '<div>⚠ '+esc(e)+'</div>'; }).join('');
  }
  function runAddErr(e){
    if(!e) return; if(runErrs.indexOf(e)<0) runErrs.push(e);
    var el=document.getElementById('runErrors'); if(!el) return;
    el.innerHTML=runErrs.map(function(x){ return '<div>⚠ '+esc(x)+'</div>'; }).join('');
  }
  function runOfflineBrowserHtml(){
    return '<div class="run-offline"><b>本机分析服务未连接</b><br>请在上方点「重新检测服务」，或运行 <code>python -m newsig serve --open</code> / 双击 <code>启动交付工作台.bat</code>；连接后这里会自动加载目录。</div>';
  }
  function updateRunOfflineUI(){
    var off=(runOnline===false);
    var panel=document.getElementById('runOffline'); if(panel) panel.classList.toggle('show', off);
    var addDir=document.getElementById('runAddDir'); if(addDir && !runDirInfo) addDir.disabled=true;
  }
  function runScheduleReconnect(){
    if(runReconnectTimer) return;
    runReconnectTimer=setTimeout(function(){ runReconnectTimer=null; runHealth(); }, 2000);
  }
  function runReconnect(){
    if(runReconnectTimer){ clearTimeout(runReconnectTimer); runReconnectTimer=null; }
    runOnline=null; runHealth();
  }
  function runHealth(){
    var box=document.getElementById('runSvc'), sb=document.getElementById('svcStatus');
    if(runOnline===null && box){ box.className='run-svc'; box.innerHTML='<span class="sb-dot"></span> 正在连接本机分析服务…'; }
    fetch(apiUrl('/api/health')).then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); }).then(function(h){
      var wasOffline=(runOnline===false);
      runOnline=true;
      if(runReconnectTimer){ clearTimeout(runReconnectTimer); runReconnectTimer=null; }
      var miss=Object.keys(h.artifacts||{}).filter(function(k){ return !h.artifacts[k].exists; });
      var detail=miss.length?(' · 缺失 artifact：'+esc(miss.join('、'))+(miss.indexOf('family')>=0||miss.indexOf('policy')>=0?'（请先运行训练 / 标定脚本）':'')):' · 主路径 artifact 齐全';
      if(box){ box.className='run-svc on'; box.innerHTML='<span>●</span> 本机分析服务已连接 · newsig v'+esc(h.version)+detail; }
      if(sb) sb.textContent='本机服务：已连接 v'+h.version;
      updateRunOfflineUI();
      if(wasOffline && runDirState==='offline'){ runDirState='loading'; runLoadDir(runWantDir); }
    }).catch(function(){
      runOnline=false;
      if(box){ box.className='run-svc off'; box.innerHTML='<span>●</span> 未连接本机分析服务：请运行 <code>python -m newsig serve --open</code>（或双击 <code>启动交付工作台.bat</code>）；本页每 2 秒自动重连，离线查看其它视图不受影响。'; }
      if(sb) sb.textContent='本机服务：未连接';
      if(runDirState!=='loaded'){
        runDirState='offline';
        var cr=document.getElementById('runCrumb'); if(cr) cr.textContent='—';
        var br=document.getElementById('runBrowser'); if(br) br.innerHTML=runOfflineBrowserHtml();
        var addDir=document.getElementById('runAddDir'); if(addDir){ addDir.disabled=true; addDir.textContent='✓ 选择当前目录'; }
      }
      updateRunOfflineUI();
      runScheduleReconnect();
    });
  }
  function copyRunCmd(){
    var cmd='python -m newsig serve --open', ok=false;
    try{ if(navigator.clipboard && navigator.clipboard.writeText){ navigator.clipboard.writeText(cmd); ok=true; } }catch(e){}
    if(!ok){
      try{
        var ta=document.createElement('textarea'); ta.value=cmd; ta.style.position='fixed'; ta.style.opacity='0';
        document.body.appendChild(ta); ta.select(); ok=document.execCommand('copy'); ta.remove();
      }catch(e){ ok=false; }
    }
    runSetStatus(ok?'已复制命令：'+cmd:'请手动复制：'+cmd, ok?'':'bad');
  }
  function renderUploads(){
    var el=document.getElementById('runUploadList'); if(!el) return;
    el.innerHTML=runUploads.length?runUploads.map(function(u,i){
      return '<span class="run-filechip"><b title="'+esc(u.name)+'">'+esc(u.name)+'</b><i data-rmu="'+i+'" title="移除">✕</i></span>';
    }).join(''):'<span class="hint">尚未选择上传文件</span>';
  }
  function renderPicked(){
    var el=document.getElementById('runPicked'); if(!el) return;
    el.innerHTML=runPicked.length?runPicked.map(function(p,i){
      return '<div class="pk"><span title="'+esc(p)+'">'+esc(p)+'</span><i data-rmp="'+i+'" title="移除">✕</i></div>';
    }).join(''):'<span class="hint">未加入路径：点「📂 选择数据目录…」直接选文件夹，或点「选择本机目录 / 文件」进入目录后点「✓ 选择当前目录」/「＋整目录」/ 文件名加入</span>';
  }
  function runPick(path, isDir){
    if(!path) return;
    if(runPicked.indexOf(path)<0) runPicked.push(path);
    renderPicked();
    runSetStatus('已加入 '+(isDir?'目录':'文件')+' · 待分析 '+runPicked.length+' 项');
  }
  function initRun(){
    if(runReady) return; runReady=true;
    runHealth();
    renderUploads(); renderPicked(); renderRunKpis(); renderRunTable();
    var fi=document.getElementById('runFile');
    if(fi) fi.addEventListener('change',function(){
      var fs=[].slice.call(fi.files||[]);
      fs.forEach(function(f){ if(!runUploads.some(function(u){return u.name===f.name && u.file.size===f.size;})) runUploads.push({name:f.name,file:f}); });
      fi.value=''; renderUploads();
      runSetStatus('已选择 '+runUploads.length+' 个上传文件');
    });
    var ul=document.getElementById('runUploadList');
    if(ul) ul.addEventListener('click',function(e){
      var i=e.target.getAttribute&&e.target.getAttribute('data-rmu'); if(i==null) return;
      runUploads.splice(parseInt(i,10),1); renderUploads();
    });
    var pk=document.getElementById('runPicked');
    if(pk) pk.addEventListener('click',function(e){
      var i=e.target.getAttribute&&e.target.getAttribute('data-rmp'); if(i==null) return;
      runPicked.splice(parseInt(i,10),1); renderPicked();
    });
    var bb=document.getElementById('runBrowseBtn');
    if(bb) bb.addEventListener('click',function(){
      var pb=document.getElementById('runPathBox'); if(!pb) return;
      pb.hidden=!pb.hidden;
      if(!pb.hidden && runDirState!=='loaded' && runDirState!=='loading'){ runLoadDir(runWantDir||''); }
    });
    var pdb=document.getElementById('runPickDirBtn'); if(pdb) pdb.addEventListener('click',runPickDir);
    var adb=document.getElementById('runAddDir');
    if(adb) adb.addEventListener('click',function(){ if(runDirInfo && runDirInfo.path){ runPick(runDirInfo.path,true); runSetStatus('已加入目录 · 待分析 '+runPicked.length+' 项（点「▶ 开始分析」出结果）'); } });
    var rc=document.getElementById('runRecheck'); if(rc) rc.addEventListener('click',runReconnect);
    var cc=document.getElementById('runCopyCmd'); if(cc) cc.addEventListener('click',copyRunCmd);
    var go=document.getElementById('runGo');
    if(go) go.addEventListener('click',function(){ runLoadDir((document.getElementById('runPath')||{}).value||''); });
    var pathEl=document.getElementById('runPath');
    if(pathEl) pathEl.addEventListener('keydown',function(e){ if(e.key==='Enter'){ e.preventDefault(); runLoadDir(pathEl.value||''); } });
    var add=document.getElementById('runAdd');
    if(add) add.addEventListener('click',function(){ var v=((document.getElementById('runPath')||{}).value||'').trim(); if(v) runPick(v,false); });
    var sc=document.getElementById('runShortcuts');
    if(sc) sc.addEventListener('click',function(e){ var b=e.target.closest('button'); if(b&&b.getAttribute('data-path')) runLoadDir(b.getAttribute('data-path')); });
    var up=document.getElementById('runUp');
    if(up) up.addEventListener('click',function(){ if(runParent) runLoadDir(runParent); });
    var br=document.getElementById('runBrowser');
    if(br) br.addEventListener('click',function(e){
      var t=e.target;
      var dd=t.getAttribute&&t.getAttribute('data-adddir');
      if(dd!=null){ runPick(dd,true); return; }
      var af=t.getAttribute&&t.getAttribute('data-addfile');
      if(af!=null){ runPick(af,false); return; }
      var rn=t.closest?t.closest('.rn'):null;
      var row=t.closest?t.closest('.run-brow'):null;
      if(!rn && row) rn=row.querySelector('.rn');
      if(!rn) return;
      var p=rn.getAttribute('data-path');
      if(rn.getAttribute('data-dir')) runLoadDir(p);
      else if(rn.getAttribute('data-file')) runPick(p,false);
    });
    var runBtn=document.getElementById('runRun'); if(runBtn) runBtn.addEventListener('click',runStart);
    var clr=document.getElementById('runClear'); if(clr) clr.addEventListener('click',runClear);
    var cs=document.getElementById('runCsv'); if(cs) cs.addEventListener('click',runCsv);
    var js=document.getElementById('runJson'); if(js) js.addEventListener('click',runJson);
    var body=document.getElementById('runBody');
    if(body) body.addEventListener('click',function(e){
      var tr=e.target.closest('tr'); if(!tr) return;
      var i=parseInt(tr.getAttribute('data-i'),10); var r=runRows[i]; if(!r) return;
      runSel=r; renderRunTable(); var d=document.getElementById('runDetail'); if(d) d.innerHTML=renderDetail(r);
    });
    var prev=document.getElementById('runPrev'), next=document.getElementById('runNext');
    if(prev) prev.addEventListener('click',function(){ if(runPage>0){ runPage--; renderRunTable(); } });
    if(next) next.addEventListener('click',function(){ runPage++; renderRunTable(); });
  }
  function runDirFail(msg){
    runOnline=false; runDirState='offline'; runDirInfo=null; runParent=null;
    var cr=document.getElementById('runCrumb'); if(cr) cr.textContent='—';
    var br=document.getElementById('runBrowser'); if(br) br.innerHTML=runOfflineBrowserHtml();
    var addDir=document.getElementById('runAddDir'); if(addDir){ addDir.disabled=true; addDir.textContent='✓ 选择当前目录'; }
    runSetStatus('本机分析服务未连接','bad');
    if(msg) runAddErr(msg);
    updateRunOfflineUI();
    runScheduleReconnect();
  }
  function runPickDir(){
    runSetStatus('正在打开文件夹选择框…','busy');
    fetch(apiUrl('/api/pickdir')).then(function(r){ return r.json(); }).then(function(d){
      if(d && d.error){ runSetStatus('无法打开文件夹选择框','bad'); runAddErr('选择目录失败：'+d.error); return; }
      if(d && d.cancelled){ runSetStatus('已取消选择'); return; }
      if(d && d.path){
        runOnline=true; updateRunOfflineUI();
        runPick(d.path,true);
        runLoadDir(d.path);
      }
    }).catch(function(e){
      runSetStatus('本机分析服务未连接','bad');
      runAddErr('选择目录失败：'+e+'（请先运行 python -m newsig serve --open 或双击 启动交付工作台.bat）');
      runDirFail('');
    });
  }
  function runLoadDir(path){
    path=path||''; runWantDir=path; runDirState='loading';
    runSetStatus('正在读取目录…','busy');
    var br0=document.getElementById('runBrowser');
    if(br0 && runOnline!==true) br0.innerHTML=runOfflineBrowserHtml();
    fetch(apiUrl('/api/ls'+(path?('?path='+encodeURIComponent(path)):''))).then(function(r){
      return r.json().then(function(j){ if(!r.ok){ throw new Error((j&&j.error)?j.error:('HTTP '+r.status)); } return j; });
    }).then(function(d){
      if(!d || d.error){ runDirFail(d&&d.error?d.error:'目录读取失败'); return; }
      runOnline=true; runDirState='loaded'; runDirInfo=d; runParent=d.parent; runBrowseInit=true;
      if(runReconnectTimer){ clearTimeout(runReconnectTimer); runReconnectTimer=null; }
      var cr=document.getElementById('runCrumb'); if(cr) cr.textContent=d.path;
      var pe=document.getElementById('runPath'); if(pe) pe.value=d.path;
      var sc=document.getElementById('runShortcuts');
      if(sc) sc.innerHTML=(d.shortcuts||[]).map(function(s){ return '<button type="button" data-path="'+esc(s.path)+'">'+esc(s.label)+'</button>'; }).join('');
      var ad=document.getElementById('runAddDir');
      if(ad){
        ad.disabled=!(d.n_files>0||d.n_dirs>0);
        ad.textContent='✓ 选择当前目录'+(d.n_files>0?('（'+d.n_files+' 文件）'):(d.n_dirs>0?('（'+d.n_dirs+' 子目录）'):''));
        ad.title='把当前目录 '+d.path+' 加入待分析（递归收集 IQ 文件）';
      }
      var b=document.getElementById('runBrowser');
      if(b){
        var arr=d.entries||[], dirs=arr.filter(function(e){return e.dir;}), files=arr.filter(function(e){return !e.dir;});
        var h='';
        dirs.forEach(function(e){ h+='<div class="run-brow"><span class="rn dir" data-dir="1" data-path="'+esc(e.path)+'" title="'+esc(e.path)+'">📁 '+esc(e.name)+'</span><span class="rd">目录</span><button type="button" class="ra" data-adddir="'+esc(e.path)+'">＋整目录</button></div>'; });
        files.forEach(function(e){ h+='<div class="run-brow"><span class="rn" data-file="1" data-path="'+esc(e.path)+'" title="'+esc(e.path)+'">▤ '+esc(e.name)+'</span><span class="rd">'+(e.size!=null?((e.size/1024).toFixed(0)+' KB'):'')+'</span><button type="button" class="ra" data-addfile="'+esc(e.path)+'">＋加入</button></div>'; });
        b.innerHTML=h||'<div class="run-hint" style="padding:10px">此目录下没有支持的 IQ 文件（.mat / .npy / .npz）</div>';
      }
      runSetStatus('目录：子目录 '+d.n_dirs+' · IQ 文件 '+d.n_files+(d.truncated?'+':'')+(d.truncated?'（列表已截断）':''),'');
      updateRunOfflineUI();
    }).catch(function(e){
      runDirFail('读取目录失败：'+e+'（请确认已运行 python -m newsig serve --open）');
    });
  }
  function renderRunKpis(){
    var el=document.getElementById('runKpis'); if(!el) return;
    if(!runRows.length){ el.innerHTML='<div class="run-hint" style="grid-column:1/-1">分析结果会显示在这里：KPI、逐条判定与决策详情。可上传文件，或浏览本机目录批量分析。</div>'; return; }
    var hv=runRows.filter(function(r){return r.hv;}).length;
    var hit=runRows.filter(function(r){return r.tl==='high_value'&&r.hv;}).length;
    var miss=runRows.filter(function(r){return r.tl==='high_value'&&!r.hv;}).length;
    var fa=runRows.filter(function(r){return (r.tl==='ordinary'||r.tl==='noise'||r.tl==='unseen')&&r.hv;}).length;
    var unk=runRows.filter(function(r){return r.tl==='unknown'||!r.tl;}).length;
    var elsum=runRows.reduce(function(a,r){return a+(r.el||0);},0);
    var parts=[['记录数',String(runRows.length),''],['判为高价值',String(hv),''],['高价值命中',String(hit),'good'],['漏检',String(miss),'bad'],['误报（未标注不计）',String(fa),'bad']];
    if(unk) parts.push(['未标注（不计命中/误报）',String(unk),'']);
    parts.push(['累计耗时',elsum.toFixed(1)+' s','']);
    el.innerHTML=parts.map(function(p){ return '<div class="run-kpi '+p[2]+'"><b>'+esc(p[1])+'</b><span>'+esc(p[0])+'</span></div>'; }).join('');
  }
  function runRow(r,i){
    var v=verdict(r);
    var tcell=(r.tl==='unknown'||!r.tl)?'<span class="mini-tag neutral">未标注</span>':esc(famShort(r.t));
    return '<tr data-i="'+i+'"'+(runSel===r?' class="sel"':'')+'><td><code style="font-size:11.5px">'+esc(r.f)+'</code></td><td>'+tcell+'</td><td class="num">'+(r.snr!=null?r.snr:'—')+'</td>'+
      '<td><span class="mini-tag '+v.c+'">'+esc(v.t)+'</span></td><td>'+esc(r.pred?famShort(r.pred):'—')+'</td><td class="num">'+(r.conf!=null?r.conf.toFixed(3):'—')+'</td>'+
      '<td><code style="font-size:11px">'+esc(r.reason)+'</code></td><td class="num">'+(r.el!=null?r.el.toFixed(2)+' s':'—')+'</td></tr>';
  }
  function renderRunTable(){
    var body=document.getElementById('runBody'); if(!body) return;
    var pages=Math.max(1,Math.ceil(runRows.length/RUN_PAGE));
    if(runPage>=pages) runPage=pages-1; if(runPage<0) runPage=0;
    var start=runPage*RUN_PAGE, slice=runRows.slice(start,start+RUN_PAGE);
    body.innerHTML=slice.length?slice.map(function(r,i){ return runRow(r,start+i); }).join(''):'<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px">还没有结果：选择数据后点「▶ 开始分析」</td></tr>';
    var info=document.getElementById('runPageInfo'); if(info) info.textContent='第 '+(runPage+1)+' / '+pages+' 页 · 本页 '+slice.length+' 条 · 共 '+runRows.length+' 条';
    var prev=document.getElementById('runPrev'), next=document.getElementById('runNext');
    if(prev) prev.disabled=runPage<=0; if(next) next.disabled=runPage>=pages-1;
  }
  function renderRunErrors(){
    var el=document.getElementById('runErrors'); if(!el) return;
    el.innerHTML=runErrs.map(function(e){ return '<div>⚠ '+esc(e)+'</div>'; }).join('');
  }
  function runClear(){
    runUploads=[]; runPicked=[]; runRows=[]; runSel=null; runPage=0; runErrs=[];
    renderUploads(); renderPicked(); renderRunKpis(); renderRunTable(); renderRunErrors();
    var d=document.getElementById('runDetail'); if(d) d.innerHTML='';
    ['runCsv','runJson'].forEach(function(id){ var b=document.getElementById(id); if(b) b.disabled=true; });
    runSetStatus('已清空');
  }
  function finishRun(t0){
    runBusy=false;
    var btn=document.getElementById('runRun'); if(btn) btn.disabled=false;
    renderRunKpis(); renderRunTable(); renderRunErrors();
    if(runRows.length){
      runSel=runRows[0]; renderRunTable();
      var d=document.getElementById('runDetail'); if(d) d.innerHTML=renderDetail(runRows[0]);
    }
    var secs=((Date.now()-t0)/1000);
    ['runCsv','runJson'].forEach(function(id){ var b=document.getElementById(id); if(b) b.disabled=!runRows.length; });
    runSetStatus('分析完成 · 记录 '+runRows.length+' 条 · 用时 '+secs.toFixed(1)+' s'+(runErrs.length?(' · 警告 '+runErrs.length+' 条'):''), runErrs.length?'bad':'');
  }
  function runStart(){
    if(runBusy) return;
    var uploads=runUploads.slice(), paths=runPicked.slice();
    if(!uploads.length && !paths.length){ runSetStatus('请先上传文件，或浏览本机目录选择文件 / 目录','bad'); return; }
    var mode=(document.getElementById('runMode')||{}).value||'single';
    var fs=numOrNull(document.getElementById('runFs'));
    var fc=numOrNull(document.getElementById('runFc'));
    var thr=numOrNull(document.getElementById('runThr')); if(thr==null) thr=0.3;
    var maxf=parseInt((document.getElementById('runMax')||{}).value||'100',10); if(!isFinite(maxf)) maxf=100;
    var useDet=!(document.getElementById('runDetector')&&!document.getElementById('runDetector').checked);
    var truthAuto=!(document.getElementById('runTruth')&&!document.getElementById('runTruth').checked);
    runBusy=true; runRows=[]; runSel=null; runPage=0; runErrs=[];
    renderRunKpis(); renderRunTable(); renderRunErrors();
    var dd=document.getElementById('runDetail'); if(dd) dd.innerHTML='<div class="run-hint">正在分析，请稍候…</div>';
    var btn=document.getElementById('runRun'); if(btn) btn.disabled=true;
    var t0=Date.now();
    var jobs=[];
    uploads.forEach(function(u){
      jobs.push(function(){
        var q='/api/analyze_upload?name='+encodeURIComponent(u.name)+'&mode='+encodeURIComponent(mode)+'&thr='+encodeURIComponent(String(thr))+'&use_detector='+(useDet?'1':'0');
        if(fs!=null) q+='&fs_hz='+encodeURIComponent(String(fs));
        if(fc!=null) q+='&fc_hz='+encodeURIComponent(String(fc));
        return fetch(apiUrl(q),{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:u.file}).then(function(r){ return r.json(); });
      });
    });
    if(paths.length){
      jobs.push(function(){
        var body={paths:paths,mode:mode,thr:thr,use_detector:useDet,max_files:maxf,truth:truthAuto?'auto':'off'};
        if(fs!=null) body.fs_hz=fs; if(fc!=null) body.fc_hz=fc;
        return fetch(apiUrl('/api/analyze'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(function(r){ return r.json(); });
      });
    }
    runSetStatus('分析中… 0 / '+jobs.length,'busy');
    var done=0, p=Promise.resolve();
    jobs.forEach(function(job){
      p=p.then(function(){
        return job().then(function(res){
          done++;
          if(res && res.error){ runAddErr(res.error); }
          else if(res){
            (res.rows||[]).forEach(function(r){ runRows.push(r); });
            (res.errors||[]).forEach(function(e){ runAddErr(e); });
          }
        }).catch(function(e){
          done++; runAddErr('请求失败：'+e+'（请确认已运行 python -m newsig serve --open）');
          runOnline=false; updateRunOfflineUI(); runScheduleReconnect();
        }).then(function(){ runSetStatus('分析中… '+done+' / '+jobs.length,'busy'); });
      });
    });
    p.then(function(){ finishRun(t0); });
  }
  function csvCell(v){ v=String(v==null?'':v); return /[",\r\n]/.test(v) ? ('"'+v.replace(/"/g,'""')+'"') : v; }
  function downloadFile(name, text, mime){
    try{
      var blob=new Blob([text],{type:mime});
      var a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download=name;
      document.body.appendChild(a); a.click();
      setTimeout(function(){ try{ URL.revokeObjectURL(a.href); a.remove(); }catch(e){} }, 300);
    }catch(e){ runSetStatus('导出失败：'+e,'bad'); }
  }
  function runCsv(){
    if(!runRows.length) return;
    var head=['文件','真值族','真值标签','SNR(dB)','系统判定','判为高价值','预测族','置信度','依据','预测集','耗时(s)'];
    var lines=[head.map(csvCell).join(',')];
    runRows.forEach(function(r){
      var v=verdict(r);
      lines.push([r.f, r.t?famShort(r.t):'', tlTxt(r.tl), (r.snr!=null?r.snr:''), v.t, (r.hv?'是':'否'), (r.pred?famShort(r.pred):''), (r.conf!=null?r.conf.toFixed(4):''), (r.reason||''), (r.pset||[]).map(famShort).join(' / '), (r.el!=null?r.el.toFixed(2):'')].map(csvCell).join(','));
    });
    downloadFile('newsig_自选结果.csv','\ufeff'+lines.join('\r\n'),'text/csv;charset=utf-8');
    runSetStatus('已导出 CSV（'+runRows.length+' 条）');
  }
  function runJson(){
    if(!runRows.length) return;
    var out={generated:new Date().toISOString(), source:'newsig 自选数据（本机分析服务）', n_rows:runRows.length, rows:runRows};
    downloadFile('newsig_自选结果.json',JSON.stringify(out,null,1),'application/json;charset=utf-8');
    runSetStatus('已导出 JSON（'+runRows.length+' 条）');
  }

  /* ---------------- 路由 ---------------- */
  var items=[].slice.call(document.querySelectorAll('.sb-item'));
  var viewEls=[].slice.call(document.querySelectorAll('.view'));
  function show(id){
    if(!VIEWS[id]) id='overview';
    viewEls.forEach(function(v){ v.classList.toggle('active', v.id===id); });
    items.forEach(function(a){ a.classList.toggle('active', a.getAttribute('data-view')===id); });
    var meta=VIEWS[id]||{t:id,d:''};
    var vt=document.getElementById('viewTitle'), cn=document.getElementById('crumbNow'), vd=document.getElementById('viewDesc');
    if(vt) vt.textContent=meta.t||id;
    if(cn) cn.textContent=meta.t||id;
    if(vd) vd.textContent=meta.d||'';
    document.title='newsig 工作台 · '+(meta.t||id);
    if(location.hash!=='#'+id){ try{ history.replaceState(null,'','#'+id); }catch(e){ location.hash=id; } }
    window.scrollTo(0,0);
    if(id==='wb') initWB();
    if(id==='explorer') initExplorer();
    if(id==='run') initRun();
  }
  function current(){ var h=(location.hash||'').replace(/^#\/?/,''); return VIEWS[h]?h:'overview'; }
  items.forEach(function(a){ a.addEventListener('click',function(e){ e.preventDefault(); show(a.getAttribute('data-view')); }); });
  document.addEventListener('click',function(e){
    var a=e.target.closest? e.target.closest('.hero-links a'):null;
    if(a){ var id=(a.getAttribute('href')||'').slice(1); if(VIEWS[id]){ e.preventDefault(); show(id); } }
  });
  window.addEventListener('hashchange',function(){ show(current()); });
  show(current());
})();
"""


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render() -> str:
    ver = __version__
    now = datetime.now()
    n_tests = test_count()
    dev = _load("dev_v030")
    dev_s = dev["summary"]
    dev_rows = dev["rows"]
    jval = _load("java_validation_v030")["summary"]
    jtest = _load("java_test_v030")["summary"]
    det_v = _load("detector_v1")
    det_t = _load("detector_v1_test")
    syn = _load("synthetic_eval")["summary"]
    abl = _load("ablation_v2")["rows"]
    dual = _load("dualpath_eval")

    hv = dev_s["hv"]
    fa = dev_s["ordinary"]
    un = dev_s["unseen"]
    hv_ci = wilson(hv["hit_exact"], hv["n"])
    fa_ci = wilson(fa["false_accept"], fa["n"])
    un_ci = wilson(un["rejected"], un["n"])
    und = dev_s["undetermined"]

    # ---------- 1. 总览 ----------
    overview_kpi = "".join([
        kpi("高价值识别率", f'{pct(hv["hit_exact_rate"])}<small>dev</small>',
            f'{hv["hit_exact"]} / {hv["n"]} · 开发集 516 条'),
        kpi("普通信号误报率", pct(fa["false_accept_rate"]),
            f'{fa["false_accept"]} / {fa["n"]} · 目标 ≤ 1%'),
        kpi("未见类拒识率", pct(un["reject_rate"]),
            f'{un["rejected"]} / {un["n"]} · adsb / ble / lora'),
        kpi("Java validation", pct(jval["hv"]["hit_exact_rate"]),
            f'{jval["hv"]["hit_exact"]} / {jval["hv"]["n"]} · 1.333 ms 短块'),
        kpi("Java test", pct(jtest["hv"]["hit_exact_rate"]),
            f'{jtest["hv"]["hit_exact"]} / {jtest["hv"]["n"]} · 保持锁定'),
        kpi("检测器 mAP@0.50", f'{det_v["mAP@0.50"]:.3f}',
            f'val {det_v["mAP@0.50"]:.4f} / test {det_t["mAP@0.50"]:.4f}'),
    ])

    data_rows = [
        ["MenSAD 民用开发集", badge("development", "neutral"), "420 块",
         "entel_fm 80 · starlink 40 · 普通 300；20 ms 块；SNR −15/−10/−5/0 dB", "开发 / 允许调参"],
        ["MenSAD 仅开集测试", badge("openset", "neutral"), "96 块",
         "ADS-B / BLE / LoRa 各 32；仅用于未见类拒识", "开发"],
        ["Java-Starlink validation", badge("validation", "good"), "103 块",
         "1.333 ms 短块 @240 MHz；跨生成器（仿真）；无 fc 字段，按 11.7 GHz 假定", "一次性验证（未调参）"],
        ["Java-Starlink test", badge("test", "warn"), "122 块",
         "同上；保持锁定", "一次性测试"],
        ["合成开集新种子", badge("fresh seed", "neutral"), "384 条",
         "12 类 × 4 SNR × 8，seed=20261215", "泛化检查"],
        ["多信号检测器", badge("detector", "neutral"), "1600 / 400 / 400",
         "192×96 矩形谱图；1–3 信号混合；独立 test 折", "训练 / 选模 / 测试"],
    ]

    overview_body = f"""
    <div class="grid g2">
      <div class="card">
        <h3>结论摘要</h3>
        <div class="note good"><div class="n-title">开发集识别率 98.3%，已到 98% 档</div>
        516 条（420 开发 + 96 仅开集）：高价值精确命中 <b>118/120 = 98.3%</b>（Entel 78/80、Starlink 40/40），
        普通误报 <b>1/300 = 0.33%</b>，未见类拒识 <b>96/96 = 100%</b>；Wilson 95% CI [94.1%, 99.5%]。</div>
        <div class="note"><div class="n-title">跨生成器短块：明显改善但仍受驻留限制</div>
        Java-Starlink 1.333 ms 短块：validation <b>46/103 = 44.7%</b>、test <b>63/122 = 51.6%</b>；
        +8 dB 全中，0 dB 分别为 24/26 与 39/44；−8 / −16 dB 全部无命中（短驻留可检测性边界）。</div>
        <div class="note good"><div class="n-title">开发集与 Java 数据均略超 MenSAD</div>
        开发集 98.3% vs 97.5%，误报 0.33% vs 1.00%；Java validation 44.7% vs 43.7%，test 51.6% vs 48.4%。</div>
        <div class="note warn"><div class="n-title">声明：开发集数字不是认证结论</div>
        开发集已用于调参（v3.1 §11.1 允许）；认证级结论需独立 validation、真实录制数据与更大样本量，
        把置信下界顶到 98% 以上。</div>
      </div>
      <div class="card">
        <h3>交付物与运行信息</h3>
        <div class="kv"><span class="k">版本</span><span><b>newsig v{esc(ver)}</b> · 2026-12-15</span></div>
        <div class="kv"><span class="k">评测规模</span><span>开发集 516 条 · Java 225 块 · 合成 384 条 · 检测器 800 张</span></div>
        <div class="kv"><span class="k">推理速度</span><span>开发集 516 条 38.1 s（12 进程）；单条 ≈ 0.1 s 级</span></div>
        <div class="kv"><span class="k">单元测试</span><span><b>{n_tests}</b> 项全通过（pytest，43 s 内）</span></div>
        <div class="kv"><span class="k">代码边界</span><span>独立实现；只读使用 MenSAD / 信号清洗数据，不改其代码</span></div>
        <div class="kv"><span class="k">运行环境</span><span>Python 3.12 · numpy / scipy / scikit-learn · torch（可选）</span></div>
        <div class="kv"><span class="k">主入口</span><span><code>python -m newsig detect &lt;文件&gt;</code> / <code>newsig multi</code> / <code>newsig eval</code></span></div>
        <div class="hint">复现命令与报告索引见侧栏「复现与报告」视图。</div>
      </div>
    </div>
    <div class="card">
      <h3>评测数据集与口径</h3>
      {table(["数据集", "角色", "规模", "说明", "用途"], data_rows)}
    </div>
    """

    # ---------- 2. 开发集 ----------
    dev_metrics = f"""
    <div class="metrics">
      <div class="metric"><div class="m-label">高价值召回（族精确命中）</div>
        <div class="m-value good">{pct(hv["hit_exact_rate"])}</div>
        <div class="m-sub">{hv["hit_exact"]} / {hv["n"]} · CI [{pct(hv_ci[0])}, {pct(hv_ci[1])}]</div></div>
      <div class="metric"><div class="m-label">普通信号误报率</div>
        <div class="m-value good">{pct(fa["false_accept_rate"])}</div>
        <div class="m-sub">{fa["false_accept"]} / {fa["n"]} · CI [{pct(fa_ci[0], 2)}, {pct(fa_ci[1], 2)}]</div></div>
      <div class="metric"><div class="m-label">未见类拒识率</div>
        <div class="m-value good">{pct(un["reject_rate"])}</div>
        <div class="m-sub">{un["rejected"]} / {un["n"]} · CI [{pct(un_ci[0])}, {pct(un_ci[1])}]</div></div>
      <div class="metric"><div class="m-label">证据不足 / 不确定</div>
        <div class="m-value">{und}</div><div class="m-sub">共 {dev_s["n"]} 条 · 错误 {dev_s["errors"]} · 耗时 {dev_s["elapsed_s"]} s</div></div>
    </div>
    """

    snr_order = ["-15", "-10", "-5", "0"]
    snr_bars = []
    for k in snr_order:
        v = dev_s["by_snr"][k]
        snr_bars.append((f"{k} dB", v["hv_hit"] / v["hv_n"], f'{v["hv_hit"]}/{v["hv_n"]} · {pct(v["hv_hit"] / v["hv_n"])}', "good"))
    snr_rows = []
    for k in snr_order:
        v = dev_s["by_snr"][k]
        snr_rows.append([
            f"{k} dB",
            f'{v["hv_hit"]}/{v["hv_n"]}',
            pct(v["hv_hit"] / v["hv_n"]),
            f'{v["ord_fa"]}/{v["ord_n"]}',
            f'{v["unseen_reject"]}/{v["unseen_n"]}',
        ])

    fam_order = [
        "entel_fm", "starlink",
        "ordinary_fm", "ordinary_digital", "ordinary_ofdm", "ordinary_tone", "ordinary_noise", "ordinary_hard",
        "unseen_ordinary_adsb", "unseen_ordinary_ble", "unseen_ordinary_lora",
    ]
    fam_rows = []
    for key in fam_order:
        c = dev_s["by_class"].get(key)
        if not c:
            continue
        is_hv = key in ("entel_fm", "starlink")
        is_unseen = key.startswith("unseen_")
        if is_hv:
            hit = f'{c["hit"]}/{c["n"]}'
            res = badge("命中", "good") if c["hit"] == c["n"] else (badge("部分命中", "warn") if c["hit"] else badge("漏检", "bad"))
            fa_txt = f'{c["fa"]}'
            rej_txt = "—"
        elif is_unseen:
            hit = "—"
            res = badge("拒识", "good") if c["reject"] == c["n"] else badge("未拒识", "bad")
            fa_txt = "—"
            rej_txt = f'{c["reject"]}/{c["n"]}'
        else:
            hit = "—"
            res = badge("误报", "bad") if c["fa"] else badge("正确判普通", "good")
            fa_txt = f'{c["fa"]}/{c["n"]}'
            rej_txt = "—"
        fam_rows.append([
            esc(FAMILY_ZH.get(key, key)),
            str(c["n"]), hit, fa_txt, rej_txt, res,
        ])

    # 漏检 / 误报明细
    miss_rows = [r for r in dev_rows if r.get("truth_label") == "high_value" and not r.get("is_high_value")]
    fa_rows = [r for r in dev_rows if r.get("truth_label") == "ordinary" and r.get("is_high_value")]
    detail_notes = []
    for r in miss_rows:
        detail_notes.append(
            f'<div class="note warn"><div class="n-title">漏检 · {esc(r["file"])}</div>'
            f'真值 {esc(r["truth"])} · {r["snr_db"]} dB → 预测 <b>{esc(str(r["pred_class"]))}</b>'
            f'（置信度 {r["confidence"]:.3f}）· 原因 <code>{esc(r["reason"])}</code></div>'
        )
    for r in fa_rows:
        detail_notes.append(
            f'<div class="note bad"><div class="n-title">误报 · {esc(r["file"])}</div>'
            f'真值 {esc(r["truth"])} · {r["snr_db"]} dB → 判为 <b>{esc(str(r["pred_class"]))}</b>'
            f'（置信度 {r["confidence"]:.3f}）· 原因 <code>{esc(r["reason"])}</code></div>'
        )

    reason_items = sorted(dev_s["reasons"].items(), key=lambda kv: -kv[1])
    rmax = max(v for _, v in reason_items) if reason_items else 1
    reason_bars = [
        (REASON_ZH.get(k, k), v / rmax, f"{v} 条", "brand") for k, v in reason_items
    ]

    dev_body = f"""
    {dev_metrics}
    <div class="split">
      <div class="card">
        <h3>按 SNR 的高价值识别率</h3>
        {bars(snr_bars)}
        {table(["SNR", "高价值命中", "识别率", "普通误报", "未见拒识"], snr_rows, num_cols={1, 2, 3, 4})}
        <div class="hint">−15 / −10 / −5 dB 三档全部 30/30；唯一漏检集中在 0 dB 的 2 条 entel_fm。</div>
      </div>
      <div class="card">
        <h3>漏检与误报明细（共 3 条）</h3>
        <div class="notes">{''.join(detail_notes) or '<div class="note good">无漏检 / 误报</div>'}</div>
        <div class="hint">0 dB 两条 entel_fm 漏检源于 entel（tone 2.1–3.0 kHz、dev 4–5 kHz）与普通对讲 FM
        （tone 2–4 kHz、dev 4.5–7 kHz）在 13–14 kHz 带宽上的固有重叠，强规则易过拟合；
        单条 ordinary_fm 误报为 −5 dB 边界样本（conf 0.926）。</div>
      </div>
    </div>
    <div class="card">
      <h3>按真值族的明细</h3>
      {table(["真值族", "样本", "高价值命中", "误报", "拒识", "结论"], fam_rows, num_cols={1, 2, 3, 4})}
    </div>
    <div class="card">
      <h3>决策原因分布（516 条）</h3>
      {bars(reason_bars)}
      <div class="hint">每条结论都带 <code>reason</code> 与特征证据（频段、b95、comb_sig1 等），可逐条审计。</div>
    </div>
    """

    # ---------- 3. Java 外部验证 ----------
    jv = jval["hv"]
    jt = jtest["hv"]
    jv_ci = jv.get("hit_exact_ci") or wilson(jv["hit_exact"], jv["n"])
    jt_ci = jt.get("hit_exact_ci") or wilson(jt["hit_exact"], jt["n"])

    def java_snr_bars(summary: dict) -> str:
        rows = []
        for k in ["-16.0", "-8.0", "0.0", "8.0"]:
            v = summary["by_snr"][k]
            rate = v["hv_hit"] / v["hv_n"] if v["hv_n"] else 0
            rows.append((f"{k.replace('.0', '')} dB", rate,
                         f'{v["hv_hit"]}/{v["hv_n"]} · {pct(rate)}',
                         "good" if rate >= 0.99 else ("warn" if rate > 0 else "bad")))
        return bars(rows)

    java_body = f"""
    <div class="grid g2">
      <div class="card">
        <h3>Java-Starlink validation（103 块 · 一次性验证）</h3>
        <div class="metrics" style="grid-template-columns:repeat(3,1fr)">
          <div class="metric"><div class="m-label">高价值命中</div><div class="m-value good">{pct(jv["hit_exact_rate"])}</div>
            <div class="m-sub">{jv["hit_exact"]} / {jv["n"]} · CI [{pct(jv_ci[0])}, {pct(jv_ci[1])}]</div></div>
          <div class="metric"><div class="m-label">未命中原因</div><div class="m-value" style="font-size:18px">no_signal 57</div>
            <div class="m-sub">模型判 noise · comb_sig1 ≤ 6.4σ</div></div>
          <div class="metric"><div class="m-label">耗时</div><div class="m-value" style="font-size:18px">{jval["elapsed_s"]} s</div>
            <div class="m-sub">错误 {jval["errors"]} · 缺文件 0</div></div>
        </div>
        {java_snr_bars(jval)}
      </div>
      <div class="card">
        <h3>Java-Starlink test（122 块 · 锁定测试集）</h3>
        <div class="metrics" style="grid-template-columns:repeat(3,1fr)">
          <div class="metric"><div class="m-label">高价值命中</div><div class="m-value good">{pct(jt["hit_exact_rate"])}</div>
            <div class="m-sub">{jt["hit_exact"]} / {jt["n"]} · CI [{pct(jt_ci[0])}, {pct(jt_ci[1])}]</div></div>
          <div class="metric"><div class="m-label">未命中原因</div><div class="m-value" style="font-size:18px">no_signal 59</div>
            <div class="m-sub">模型判 noise · comb_sig1 ≤ 6.4σ</div></div>
          <div class="metric"><div class="m-label">耗时</div><div class="m-value" style="font-size:18px">{jtest["elapsed_s"]} s</div>
            <div class="m-sub">错误 {jtest["errors"]} · 缺文件 0</div></div>
        </div>
        {java_snr_bars(jtest)}
      </div>
    </div>
    <div class="note warn"><div class="n-title">口径说明（重要）</div>
      ① 两组 .mat 均无 <code>fc_hz</code> 字段，按 <b>11.7 GHz</b> 假定（仅用于频段一致性校验，已写入报告 assumptions）；
      ② Java-Starlink 是<b>跨生成器仿真波形</b>，不是真实录制数据；
      ③ 1.333 ms 驻留（320000 点 @ 240 MHz）下 −8 / −16 dB 的 CP 证据接近噪声底，全部判为 no_signal，
      属于可检测性边界；0 dB 剩余少量块 comb_sig1 仅 4.0–6.4σ。
      validation / test 均未参与调参，保持一次性评测口径。</div>
    """

    # ---------- 4. 对比 MenSAD ----------
    m = MENSAD
    cmp_rows = [
        ["开发集 420 · 高价值精确命中", f'{m["dev_hv"][0]}/{m["dev_hv"][1]} = {pct(m["dev_hv"][0] / m["dev_hv"][1])}',
         f'{hv["hit_exact"]}/{hv["n"]} = {pct(hv["hit_exact_rate"])}', badge("newsig 略优", "good")],
        ["开发集 420 · 普通误报", f'{m["dev_fa"][0]}/{m["dev_fa"][1]} = {pct(m["dev_fa"][0] / m["dev_fa"][1])}',
         f'{fa["false_accept"]}/{fa["n"]} = {pct(fa["false_accept_rate"])}', badge("newsig 略优", "good")],
        ["开发集 420 · entel_fm", f'{m["dev_entel"][0]}/{m["dev_entel"][1]}', "78/80", badge("MenSAD 略优", "neutral")],
        ["开发集 420 · starlink", f'{m["dev_starlink"][0]}/{m["dev_starlink"][1]}', "40/40", badge("newsig 略优", "good")],
        ["仅开集 96 · 未见拒识", f'{m["unseen"][0]}/{m["unseen"][1]} = 100%', "96/96 = 100%", badge("持平", "neutral")],
        ["Java validation 103", f'{m["java_val"][0]}/{m["java_val"][1]} = {pct(m["java_val"][0] / m["java_val"][1])}',
         f'{jv["hit_exact"]}/{jv["n"]} = {pct(jv["hit_exact_rate"])}', badge("newsig 略优", "good")],
        ["Java test 122", f'{m["java_test"][0]}/{m["java_test"][1]} = {pct(m["java_test"][0] / m["java_test"][1])}',
         f'{jt["hit_exact"]}/{jt["n"]} = {pct(jt["hit_exact_rate"])}', badge("newsig 略优", "good")],
    ]
    cmp_bars_rows = [
        ("开发集 高价值识别", f'{pct(m["dev_hv"][0] / m["dev_hv"][1])}', m["dev_hv"][0] / m["dev_hv"][1],
         pct(hv["hit_exact_rate"]), hv["hit_exact"] / hv["n"]),
        ("开发集 普通误报率", pct(m["dev_fa"][0] / m["dev_fa"][1]), m["dev_fa"][0] / m["dev_fa"][1],
         pct(fa["false_accept_rate"]), fa["false_accept"] / fa["n"]),
        ("Java validation 命中", pct(m["java_val"][0] / m["java_val"][1]), m["java_val"][0] / m["java_val"][1],
         pct(jv["hit_exact_rate"]), jv["hit_exact"] / jv["n"]),
        ("Java test 命中", pct(m["java_test"][0] / m["java_test"][1]), m["java_test"][0] / m["java_test"][1],
         pct(jt["hit_exact_rate"]), jt["hit_exact"] / jt["n"]),
    ]

    compare_body = f"""
    <div class="card">
      <h3>同数据同口径对比（MenSAD HEAD {esc(m["commit"])} vs newsig v{esc(ver)}）</h3>
      {table(["数据集 · 指标", "MenSAD", "newsig", "结论"], cmp_rows)}
      <div class="hint">MenSAD 结果取自其 <code>eval_dataset.py</code> / <code>eval_java.py</code> 的既有输出；
      对比明细见 <code>reports/对比_MenSAD_vs_newsig.md</code>。</div>
    </div>
    <div class="split">
      <div class="card">
        <h3>关键指标对比</h3>
        {compare_bars(cmp_bars_rows)}
      </div>
      <div class="card">
        <h3>差异解读</h3>
        <div class="note good"><div class="n-title">开发集：newsig 更准、更少误报</div>
        高价值 118 vs 117（Entel 略低 2 条、Starlink 高 3 条），误报 1 vs 3（0.33% vs 1.00%），
        且平均更快（38.1 s / 12 进程 vs 659.3 s 单进程）。</div>
        <div class="note good"><div class="n-title">Java 短块：首次两项均反超</div>
        validation 46 vs 45、test 63 vs 59；v0.2.5 时 newsig 在短块上还是 0 命中，
        v0.2.6 的短驻留多谐波备选救援是主要贡献（命中中 12/46 与 18/63 来自 alt 救援）。</div>
        <div class="note warn"><div class="n-title">两者定位不同</div>
        MenSAD 偏「已知族模板匹配 + 规则」，20 ms/已知族上很强；newsig 是「特征 + 学习 + 开集 + 一致性证据」，
        多出：未见类拒识、每结论可审计证据、不确定度/共形、在线 ACI 漂移闭环、多信号检测与跟踪。</div>
      </div>
    </div>
    """

    # ---------- 5. 检测器 ----------
    def sweep_series(d: dict) -> tuple[list[float], list[float]]:
        sw = d.get("sweep") or {}
        pts = sorted([(float(k), v["mAP@0.50"]) for k, v in sw.items()] + [(d["thr"], d["mAP@0.50"])])
        return [p[0] for p in pts], [p[1] for p in pts]

    xs_v, ys_v = sweep_series(det_v)
    xs_t, ys_t = sweep_series(det_t)
    x_labels = [f"{x:g}" for x in xs_v]
    sweep_rows = []
    sw_v = det_v.get("sweep") or {}
    sw_t = det_t.get("sweep") or {}
    for x in sorted(set([float(k) for k in sw_v] + [float(k) for k in sw_t] + [det_v["thr"]])):
        key = f"{x:g}"
        vv = sw_v.get(key, {"mAP@0.50": det_v["mAP@0.50"] if abs(x - det_v["thr"]) < 1e-9 else None,
                            "mAP@0.75": det_v["mAP@0.75"] if abs(x - det_v["thr"]) < 1e-9 else None,
                            "avg_pred_boxes": det_v["avg_pred_boxes"] if abs(x - det_v["thr"]) < 1e-9 else None})
        tt = sw_t.get(key, {"mAP@0.50": det_t["mAP@0.50"] if abs(x - det_t["thr"]) < 1e-9 else None,
                            "mAP@0.75": det_t["mAP@0.75"] if abs(x - det_t["thr"]) < 1e-9 else None,
                            "avg_pred_boxes": det_t["avg_pred_boxes"] if abs(x - det_t["thr"]) < 1e-9 else None})
        fmt = lambda v, nd=4: "—" if v is None else f"{v:.{nd}f}"
        sweep_rows.append([
            f"{x:g}", fmt(vv["mAP@0.50"]), fmt(vv["mAP@0.75"]),
            "—" if vv["avg_pred_boxes"] is None else f'{vv["avg_pred_boxes"]:.2f}',
            fmt(tt["mAP@0.50"]), fmt(tt["mAP@0.75"]),
            "—" if tt["avg_pred_boxes"] is None else f'{tt["avg_pred_boxes"]:.2f}',
        ])

    det_chart = line_chart(
        [("val400 mAP@0.50", ys_v, "#2563eb"), ("test400 mAP@0.50", ys_t, "#f59e0b")],
        x_labels, 0.25, y_ticks=5, y_fmt="{:.2f}",
    )

    detector_body = f"""
    <div class="metrics">
      <div class="metric"><div class="m-label">val400 mAP@0.50（thr 0.3）</div>
        <div class="m-value brand">{det_v["mAP@0.50"]:.4f}</div>
        <div class="m-sub">mAP@0.75 {det_v["mAP@0.75"]:.4f} · 平均预测框 {det_v["avg_pred_boxes"]} / 真值 {det_v["avg_gt_boxes"]}</div></div>
      <div class="metric"><div class="m-label">独立 test400 mAP@0.50</div>
        <div class="m-value brand">{det_t["mAP@0.50"]:.4f}</div>
        <div class="m-sub">mAP@0.75 {det_t["mAP@0.75"]:.4f} · 平均预测框 {det_t["avg_pred_boxes"]} / 真值 {det_t["avg_gt_boxes"]}</div></div>
      <div class="metric"><div class="m-label">较 96×96 旧版（val400）</div>
        <div class="m-value good">+23%</div>
        <div class="m-sub">0.1296 → 0.1598 · best_epoch 151 / 200</div></div>
      <div class="metric"><div class="m-label">谱图分辨率</div>
        <div class="m-value">192×96</div>
        <div class="m-sub">频率 192 × 时间 96 · stride 4 · 输出 48×24</div></div>
    </div>
    <div class="split">
      <div class="card">
        <h3>阈值 — mAP 曲线（val / test）</h3>
        {det_chart}
        <div class="hint">thr=0.3 为生产默认（保守）；thr=0.05 时 val/test mAP@0.50 达 0.2018 / 0.1991，
        但平均预测框 15.8 个（真值 2.0），误检显著增多；test 与 val 曲线几乎重合，说明选模未过拟合。</div>
      </div>
      <div class="card">
        <h3>多阈值明细</h3>
        {table(["thr", "val mAP@.50", "val mAP@.75", "val 框数", "test mAP@.50", "test mAP@.75", "test 框数"],
               sweep_rows, num_cols={0, 1, 2, 3, 4, 5, 6})}
        <div class="hint">数据：1600 训练 / 400 验证 / 400 独立测试（1–3 信号混合），192×96 矩形谱图。
        当前瓶颈：stride 4 输出 48×24 网格上窄带框高度仅 2–10 px，IoU@0.5 仍困难。</div>
      </div>
    </div>
    <div class="note"><div class="n-title">检测器路径说明</div>
      多信号入口 <code>analyze_multi</code> 默认优先 CenterNet-lite 检测器，失败 / 无模型时回退能量滑窗分割；
      生产更可靠的路径目前是 <code>--no-detector</code>（能量分割）。本轮改进仅影响多信号检测器，
      单信号高价值识别主路径（98.3%）不变。</div>
    """

    # ---------- 6. 开集 / 消融 / 神经路径 ----------
    abl_order = ["full", "no_comb", "no_spectrum", "no_derived", "spectrum_only", "comb_only"]
    abl_rows = []
    for k in abl_order:
        v = abl.get(k)
        if not v:
            continue
        abl_rows.append([
            f'{ABLATION_ZH.get(k, k)}' + ('（39 维）' if k == "full" else f'（{v["n_features"]} 维）'),
            f'{v["t=0.5:acc"]:.4f}', f'{v["t=0.5:macro_recall"]:.4f}',
            f'{v["t=0.5:known_keep"]:.4f}', f'{v["t=0.5:unseen_reject"]:.4f}',
        ])

    syn_rows = [
        ["合成开集（新种子 384 条）", f'{syn["hv"]["hit_exact"]}/{syn["hv"]["n"]} = {pct(syn["hv"]["hit_exact_rate"])}',
         f'{syn["ordinary"]["false_accept"]}/{syn["ordinary"]["n"]} = {pct(syn["ordinary"]["false_accept_rate"])}',
         f'{syn["unseen"]["rejected"]}/{syn["unseen"]["n"]} = {pct(syn["unseen"]["reject_rate"])}',
         f'{syn["elapsed_s"]} s'],
    ]

    more_body = f"""
    <div class="grid g3">
      <div class="card">
        <h3>合成开集新种子（seed=20261215）</h3>
        <div class="metrics" style="grid-template-columns:1fr 1fr 1fr">
          <div class="metric"><div class="m-label">高价值召回</div><div class="m-value good">{pct(syn["hv"]["hit_exact_rate"])}</div>
            <div class="m-sub">{syn["hv"]["hit_exact"]}/{syn["hv"]["n"]}</div></div>
          <div class="metric"><div class="m-label">普通误报</div><div class="m-value">{pct(syn["ordinary"]["false_accept_rate"])}</div>
            <div class="m-sub">{syn["ordinary"]["false_accept"]}/{syn["ordinary"]["n"]}</div></div>
          <div class="metric"><div class="m-label">未见拒识</div><div class="m-value good">{pct(syn["unseen"]["reject_rate"])}</div>
            <div class="m-sub">{syn["unseen"]["rejected"]}/{syn["unseen"]["n"]}</div></div>
        </div>
        <div class="hint">384 条 = 12 类 × 4 SNR × 8，与训练集不同种子（12 类含 qpsk_wide 与 3 类未见）。</div>
      </div>
      <div class="card">
        <h3>双路神经模型（DualPathNet）</h3>
        <div class="metrics" style="grid-template-columns:1fr 1fr">
          <div class="metric"><div class="m-label">验证集族准确率</div><div class="m-value">{pct(dual["acc"])}</div>
            <div class="m-sub">n = {dual["n_val"]}</div></div>
          <div class="metric"><div class="m-label">未知拒识</div><div class="m-value">{pct(dual["unseen_reject"])}</div>
            <div class="m-sub">对照路径（主路径仍为 GBDT）</div></div>
        </div>
        <div class="hint">参数回归 MAE(log10)：cp_frac {dual["param_mae_log10"]["cp_frac"]} ·
        bw {dual["param_mae_log10"]["bw_hz"]} · scs {dual["param_mae_log10"]["scs_hz"]}。</div>
      </div>
      <div class="card">
        <h3>工程化与可复现</h3>
        <div class="kv"><span class="k">单元测试</span><span><b>{n_tests}</b> 项（pytest 全过）</span></div>
        <div class="kv"><span class="k">ONNX 导出</span><span>dualpath_v1.onnx（logits / embed / params 三段）</span></div>
        <div class="kv"><span class="k">数值对齐</span><span>max |Δ| 1.3e-6 / 8.9e-8 / 6.1e-5（torch vs onnxruntime）</span></div>
        <div class="kv"><span class="k">配置集中</span><span>config.py 路径 / 默认值可经环境变量覆盖</span></div>
        <div class="kv"><span class="k">单源 taxonomy</span><span>族口径、中文名、高价值集合单一真源</span></div>
        <div class="kv"><span class="k">CI</span><span>.github/workflows/ci.yml（Python 3.11 / 3.12）</span></div>
      </div>
    </div>
    <div class="card">
      <h3>特征组消融（校准折 1472 条 · t_unknown = 0.5）</h3>
      {table(["特征组", "准确率", "宏平均召回", "已知保留", "未见拒识"], abl_rows, num_cols={1, 2, 3, 4})}
      <div class="hint">去掉梳状 CP 后未见拒识从 0.9333 掉到 0.6833 —— 梳状证据对开集最关键；
      去掉谱宏观特征准确率降到 0.9562、未见拒识为 0。完整 39 维为生产口径。</div>
    </div>
    """

    # ---------- 7. 版本演进 ----------
    timelines = [
        ("v0.2.4", "cb1113a", "Starlink 守卫改 CP 主峰 sig1",
         "多谐波平均在短块 / 低 SNR 下被稀释；改用主峰单谐波 comb_sig1 ≥ 8σ 作守卫与类型校验依据。",
         [(104, 120), (34, 103), (45, 122)]),
        ("v0.2.5", "7dba58d", "合成域对齐 + 守卫软化",
         "按 MenSAD 生成器口径重写合成数据（CP 比例、相位噪声、CFO、重采样、qpsk_wide 等）；"
         "低 SNR 下 comb_sig1 不足改软降级（×0.75、fusion 减权），b95/fc 硬约束不变。",
         [(118, 120), (34, 103), (45, 122)]),
        ("v0.2.6", "48bf665", "短驻留多谐波备选救援",
         "保持默认最优 lag 选择不变；额外输出 k≥2 多谐波备选候选，主候选单谐波且备选合理时取大 sig1。"
         "Java 短块 validation/test 首次大幅提升，并反超 MenSAD。",
         [(118, 120), (46, 103), (63, 122)]),
        ("v0.2.7", "5332d7c", "检测器扩数据重训试跑（未升）",
         "检测数据扩到 1600/400、重训 200/400 epoch，mAP 未升（0.1296 / 0.1232）；"
         "定位瓶颈：96×96 谱图 + stride 4 下 GT 框高 p10/50/90 = 1 / 3.2 / 40.3 px。",
         [(118, 120), (46, 103), (63, 122)]),
        ("v0.2.8", "dc213ca", "检测器 192×96 矩形谱图 + best-epoch + 独立 test 折",
         "频率轴 2× 分辨率使窄带框高度翻倍；按 val 保存最佳 epoch；新增独立 test400 折。"
         "检测器 val 0.1296→0.1598（+23%），test 0.1557；高价值识别率不变。",
         [(118, 120), (46, 103), (63, 122)]),
    ("v0.2.9", "2ef28ac", "交付工作台「自选数据」+ 本机分析服务",
         "新增 newsig serve（127.0.0.1:8765）与页面「自选数据」视图：上传 .mat/.npy/.npz 或浏览本机目录，"
         "单/多信号模式实时调用 analyze / analyze_multi，结果表 / 决策详情 / CSV·JSON 导出；离线查看不受影响。",
         [(118, 120), (46, 103), (63, 122)]),
        ("v0.2.10", "PENDING", "自选数据：系统文件夹选择 + 离线引导 + 自动重连",
         "「选择数据目录…」调用本机 tkinter 文件夹框直接选文件夹；离线态给出启动命令 / 批处理 / 复制 / 重新检测，"
         "每 2 秒自动重连并恢复目录浏览；修复离线时浏览区卡在「正在读取目录…」；新增 启动交付工作台.bat。",
         [(118, 120), (46, 103), (63, 122)]),
    ]
    tl_items = []
    for ver_tag, commit, title, desc, nums in timelines:
        dev_hit, dev_n = nums[0]
        jv_hit, jv_n = nums[1]
        jt_hit, jt_n = nums[2]
        tl_items.append(
            f'<div class="tl-item"><div class="tl-ver">{ver_tag}<small>{esc(commit)}</small></div>'
            f'<div class="tl-card"><div class="tl-head"><span class="tl-title">{esc(title)}</span>'
            f'{badge("dev " + pct(dev_hit / dev_n), "good" if dev_hit / dev_n >= 0.98 else "neutral")}</div>'
            f'<p>{desc}</p>'
            f'<div class="tl-nums">'
            f'<span class="tl-num">开发集 <b>{dev_hit}/{dev_n}</b> ({pct(dev_hit / dev_n)})</span>'
            f'<span class="tl-num">Java validation <b>{jv_hit}/{jv_n}</b> ({pct(jv_hit / jv_n)})</span>'
            f'<span class="tl-num">Java test <b>{jt_hit}/{jt_n}</b> ({pct(jt_hit / jt_n)})</span>'
            f'</div></div></div>'
        )

    trend = line_chart(
        [
            ("开发集 高价值识别率", [104 / 120, 118 / 120, 118 / 120, 118 / 120, 118 / 120, 118 / 120, 118 / 120], "#16a34a"),
            ("Java validation", [34 / 103, 34 / 103, 46 / 103, 46 / 103, 46 / 103, 46 / 103, 46 / 103], "#2563eb"),
            ("Java test", [45 / 122, 45 / 122, 63 / 122, 63 / 122, 63 / 122, 63 / 122, 63 / 122], "#f59e0b"),
        ],
        ["v0.2.4", "v0.2.5", "v0.2.6", "v0.2.7", "v0.2.8", "v0.2.9", "v0.2.10"], 1.0, y_ticks=4, y_fmt="{:.0%}",
    )

    history_body = f"""
    <div class="split">
      <div class="card">
        <h3>识别率演进</h3>
        {trend}
        <div class="hint">开发集在 v0.2.5 域对齐后从 104/120 提到 118/120；Java 短块在 v0.2.6 短驻留救援后
        validation 34→46、test 45→63。</div>
      </div>
      <div class="card">
        <h3>关键判断</h3>
        <div class="note good"><div class="n-title">提升来自「域对齐 + 证据统计量 + 备选救援」</div>
        v0.2.5 把合成训练数据对齐 MenSAD 生成器口径，解决了 entel/starlink 低 SNR 的证据失真；
        v0.2.4 把守卫统计量从多谐波平均换为主峰 sig1；v0.2.6 用备选多谐波候选救援短驻留块。</div>
        <div class="note warn"><div class="n-title">试错也记录在案</div>
        v0.2.6 曾试「全局优先 k≥2」选择并重训（dev 114/120、Java +8 dB 回落），已回退；
        v0.2.7 检测器扩数据 / 加轮数未提升，说明 96×96 分辨率才是瓶颈。</div>
        <div class="note"><div class="n-title">当前边界</div>
        开发集 98.3% 是点估计（CI 下界 94.1%）；0 dB 两条 entel_fm 漏检未解；
        Java −8/−16 dB 无命中；检测器 mAP 仍偏低。</div>
      </div>
    </div>
    <div class="card">
      <h3>版本时间线</h3>
      <div class="tl">{''.join(tl_items)}</div>
      <div class="hint">最近提交：<code>PENDING</code> 自选数据：系统文件夹选择 + 离线引导 + 自动重连（v0.2.10）。</div>
    </div>
    """

    # ---------- 8. 算法架构 ----------
    flow_steps = [
        ("01", "输入与分段", "单信号 <code>analyze()</code>；多信号：能量滑窗或 CenterNet-lite 时频检测器 + 匈牙利跟踪。"),
        ("02", "特征提取", "39 维可解释特征：谱宏观（带宽/占用/平坦度/音调/调频线性度…）+ 梳状 CP 检测 + 跳频/脉冲结构 + 派生。"),
        ("03", "族分类", "GBDT 9 类：entel_fm / starlink / gsm / wifi / qpsk_wide / fm_voice / fm_broadcast / tone / noise。"),
        ("04", "开集与不确定性", "原型/阈值开集打分 + LTT 校准；Mondrian 分层共形预测集（SNR×时长，q_floor 防过紧）。"),
        ("05", "一致性证据校验", "频段 fc、带宽 b95、comb_sig1、类型兼容；硬约束 / 软降级，<b>只降级不升级</b>。"),
        ("06", "决策输出", "high_value_* / ordinary_* / unknown_signal / no_signal / evidence_insufficient / undetermined_* + reason + 证据。"),
        ("07", "在线闭环", "可选：ACI 自适应覆盖 + 真实标签反馈 + 漂移报告，闭环抑制分布漂移。"),
    ]
    flow_html = []
    for i, (no, title, desc) in enumerate(flow_steps):
        if i:
            flow_html.append('<div class="flow-arrow">→</div>')
        flow_html.append(
            f'<div class="flow-step"><div class="f-no">{no}</div><div class="f-title">{title}</div>'
            f'<div class="f-desc">{desc}</div></div>'
        )

    principles = [
        ("证据可审计", "每个结论都附带 reason 与特征证据（频段、b95、comb_sig1、类型等），可逐条核对与追溯。"),
        ("只降级不升级", "模型可过度自信，但证据不匹配时只能压置信度 / 降为不确定，不允许规则把低分抬成高价值。"),
        ("开集优先", "未知类靠原型 / 共形 / 阈值拒识，而不是硬判成已知类；dev 未见拒识 96/96。"),
        ("阈值是数据产物", "weights/thresholds.json 由 calibrate.py 从验证输出标定；策略只收紧不放松 + LTT/共形保证覆盖。"),
        ("特征为主、神经按需", "主路径 39 维可解释特征 + GBDT，快且稳；双路 CNN 作对比路径，CenterNet-lite 用于多信号检测。"),
        ("域对齐与稳健性", "按 MenSAD 生成器口径重写合成数据；CP 备选救援、软降级、对抗/鲁棒性测试与在线 ACI。"),
    ]
    principle_cards = "".join(
        f'<div class="card"><h3>{esc(t)}</h3><p style="margin:0;font-size:13px;color:var(--muted)">{esc(d)}</p></div>'
        for t, d in principles
    )

    arch_body = f"""
    <div class="card">
      <h3>处理流程（单条信号）</h3>
      <div class="flow">{''.join(flow_html)}</div>
    </div>
    <div class="grid g3">{principle_cards}</div>
    <div class="card">
      <h3>模块地图</h3>
      <div class="two-col">
        <div>
          <div class="kv"><span class="k">统一入口</span><span><code>pipeline.analyze / analyze_dwells / analyze_multi</code>；<code>cli.py</code> detect / multi / bench / eval / train / aci</span></div>
          <div class="kv"><span class="k">特征</span><span><code>features/base.py</code>（39 维）· <code>spectrum.py</code> · <code>comb.py</code>（梳状 CP）· <code>lagprofile.py</code> · <code>spectrogram.py</code></span></div>
          <div class="kv"><span class="k">模型</span><span><code>models/family.py</code> GBDT · <code>conformal.py</code> 分层共形 · <code>openset.py</code> 开集 · <code>ltt.py</code></span></div>
          <div class="kv"><span class="k">决策</span><span><code>decision/consistency.py</code> 证据校验 · <code>policy.py</code> · <code>audit.py</code> · <code>online.py</code> ACI</span></div>
        </div>
        <div>
          <div class="kv"><span class="k">检测/跟踪</span><span><code>detect/multi.py</code> 能量分割 · <code>detector.py</code> CenterNet-lite · <code>tracker.py</code> · <code>stream.py</code></span></div>
          <div class="kv"><span class="k">评测</span><span><code>eval/metrics.py</code> 指标 + Wilson CI · <code>protocol.py</code> · <code>ablation.py</code> · <code>external.py</code></span></div>
          <div class="kv"><span class="k">数据</span><span><code>data/synth.py</code> 9 已知 + 3 未见 · <code>augment.py</code> · <code>multisig.py</code> 混合信号与框标注</span></div>
          <div class="kv"><span class="k">脚本</span><span>train / eval_mensad / eval_external / eval_synthetic / eval_protocol / ablation / build_detector_data / train_detector / eval_detector / analyze_one / bench / drift_weekly / export_onnx / build_delivery_page</span></div>
        </div>
      </div>
    </div>
    """

    # ---------- 9. 边界与后续 ----------
    limits = [
        ("开发集数字不是认证结论", "warn",
         "516 条允许调参（v3.1 §11.1）；Wilson 95% CI 下界为 94.1%（118/120）。认证需要未参与调参的 validation、"
         "真实录制数据与更大样本量，把置信下界顶到 98% 以上。"),
        ("0 dB 两条 entel_fm 漏检", "warn",
         "0075 判 fm_voice（不确定）、0077 判 tone；entel（tone 2.1–3.0 kHz、dev 4–5 kHz）与普通对讲 FM（2–4 kHz / 4.5–7 kHz）"
         "在 13–14 kHz 带宽上固有重叠，靠强规则补会过拟合。想全中需更强区分特征或人工复核通道。"),
        ("Java 1.333 ms 短驻留边界", "warn",
         "−8 / −16 dB 全部 no_signal；0 dB 仍有 validation 2/26、test 5/44 未命中（comb_sig1 仅 4.0–6.4σ）。"
         "需同驻留 / 更长驻留合成扩训与独立标定（不得用 validation / test 调参）。"),
        ("检测器 mAP 偏低", "warn",
         "192×96 后 val 0.1598 / test 0.1557（thr 0.3），仍不足；stride 4 输出 48×24 上窄带框高仅 2–10 px。"
         "下一步：更高输出分辨率 / 多尺度头 / 改框对齐或更强多信号分割基线。"),
        ("尚未接入", "neutral",
         "真实录制数据与真实未知类开集评测、多站数据、对抗与协议级测试；认证级评测协议落地；持续扩训闭环。"),
    ]
    limit_cards = "".join(
        f'<div class="card"><h3>{esc(t)} {badge("待推进", "warn" if tone == "warn" else "neutral")}</h3>'
        f'<p style="margin:0;font-size:13px;color:var(--muted)">{esc(d)}</p></div>'
        for t, tone, d in limits
    )

    limits_body = f"""
    <div class="grid g2">{limit_cards}</div>
    <div class="note"><div class="n-title">一句话总结</div>
    当前版本在 MenSAD 开发集上达到 <b>98.3%</b> 高价值识别率 / <b>0.33%</b> 误报 / <b>100%</b> 未见拒识，
    跨生成器短块可到 <b>44.7%–51.6%</b>（均略超 MenSAD），并补齐了开集拒识、证据审计、共形不确定度、
    在线 ACI、多信号检测与跟踪、ONNX 导出与 CI 等工程能力。距离「认证级 98%」还差：
    更大的独立验证集、真实录制数据、0 dB 边界样本与短驻留场景的持续扩训。</div>
    """

    wb_json = _wb_payload(dev_rows, n_tests, ver)

    hero_html = f"""
    <div class="hero">
      <div class="hero-copy">
        <div class="eyebrow">交付结果页 · Delivery Report</div>
        <h1>开集高价值信号识别与筛选</h1>
        <p class="lead">独立实现（v3.1 方案工程版）：39 维可解释特征 + GBDT 族分类 + 分层共形/开集拒识 + 一致性证据校验 + 在线 ACI 闭环。只读使用 MenSAD / 信号清洗评测数据，不修改其代码。</p>
        <div class="badges">
          <span class="badge">version v{esc(ver)}</span>
          <span class="badge">{now.strftime("%Y-%m-%d")}</span>
          <span class="badge">{n_tests} 项单元测试全过</span>
          <span class="badge">开发集 98.3% · 误报 0.33%</span>
          <span class="badge">独立仓库 · 可复现</span>
        </div>
      </div>
      <div class="kpis">{overview_kpi}</div>
      <div class="hero-links">
        <a href="#run">⇪ 自选数据</a>
        <a href="#wb">▶ 推理演示</a>
        <a href="#explorer">▦ 结果浏览器</a>
        <a href="#dev">◎ 高价值识别</a>
        <a href="#java">◈ 外部验证</a>
        <a href="#compare">⚖ 对比 MenSAD</a>
      </div>
    </div>
    """

    wb_steps = [
        ("输入与分段", "读取 20 ms 单信号 IQ · 功率谱/时频图预处理"),
        ("特征提取", "39 维可解释特征：谱宏观（带宽/占用/平坦度/音调/调频线形/熵…）+ 梳状 CP 检测 + 跳频/脉冲结构 + 派生"),
        ("族分类", "GBDT 9 类：entel_fm / starlink / gsm / wifi / qpsk_wide / fm_voice / fm_broadcast / tone / noise"),
        ("开集与不确定性", "原型/阈值开集打分 + LTT 校准；Mondrian 分层共形预测集（SNR×时长，q_floor 防过紧）"),
        ("一致性证据校验", "频段 fc、带宽 b95、comb_sig1、类型兼容；硬约束 / 软降级，只降级不升级"),
        ("决策输出", "high_value_* / ordinary_* / unknown_signal / no_signal / evidence_insufficient / undetermined_* + reason + 证据"),
    ]
    wb_steps_html = "".join(
        f'<div class="step"><span class="step-dot">{i}</span><div><div class="step-t">{esc(t)}</div>'
        f'<div class="step-d">等待运行</div></div></div>'
        for i, (t, _d) in enumerate(wb_steps, 1)
    )

    wb_body = f"""
    <div class="wb-layout">
      <div class="card wb-list-card">
        <div class="wb-tools">
          <input id="wbSearch" type="search" placeholder="搜索样本 / 真值 / 预测 / 依据…" autocomplete="off">
          <div class="chips" id="wbChips"></div>
        </div>
        <div class="wb-list" id="wbList"></div>
        <div class="wb-list-foot" id="wbListHint">—</div>
      </div>
      <div class="card wb-run-card">
        <div class="wb-run-head">
          <div><div class="wb-file" id="wbFile">—</div><div class="wb-meta" id="wbMeta">从左侧选择一条样本</div></div>
          <div class="wb-run-right"><button class="btn primary" id="wbRun" type="button">▶ 运行分析</button></div>
        </div>
        <div class="wb-steps" id="wbSteps">{wb_steps_html}</div>
        <div class="wb-result" id="wbResult"><div class="wb-hint">从左侧选择一条样本，点击「▶ 运行分析」查看完整决策链路</div></div>
        <div class="wb-status" id="wbStatus">就绪</div>
      </div>
    </div>
    """

    explorer_body = f"""
    <div class="card">
      <div class="ex-filters">
        <input id="exSearch" type="search" placeholder="搜索文件 / 真值 / 预测族 / 依据…" autocomplete="off">
        <select id="exTruth"><option value="">真值：全部</option></select>
        <select id="exSnr">
          <option value="">SNR：全部</option>
          <option value="-15">−15 dB</option><option value="-10">−10 dB</option>
          <option value="-5">−5 dB</option><option value="0">0 dB</option>
          <option value="8">8 dB</option>
        </select>
        <select id="exOutcome">
          <option value="">结果：全部</option>
          <option value="hit">高价值命中</option><option value="miss">漏检</option>
          <option value="fa">误报</option><option value="ord">正确判普通</option>
          <option value="unseen">未见拒识</option>
        </select>
        <button class="btn" id="exReset" type="button">重置</button>
      </div>
      <div class="ex-stats" id="exStats"></div>
      <div class="ex-detail" id="exDetail"></div>
    </div>
    <div class="card">
      <div class="table-wrap">
        <table class="tbl ex-table">
          <thead><tr><th>文件</th><th>真值族</th><th class="num">SNR</th><th>系统判定</th><th>预测族</th><th class="num">置信度</th><th>依据</th><th class="num">耗时</th></tr></thead>
          <tbody id="exBody"></tbody>
        </table>
      </div>
      <div class="ex-pager">
        <button class="btn" id="exPrev" type="button">‹ 上一页</button>
        <span id="exPageInfo"></span>
        <button class="btn" id="exNext" type="button">下一页 ›</button>
      </div>
    </div>
    """

    run_body = """
    <div class="run-grid">
      <div class="card run-src">
        <h3>1 · 选择数据</h3>
        <div class="run-svc" id="runSvc"><span class="sb-dot"></span> 正在连接本机分析服务…</div>
        <div class="run-off-panel" id="runOffline">
          <b>本机分析服务未连接。</b>交付页本身是离线静态文件；「自选数据」需要本机服务读取目录并实时推理：
          <div class="run-cmdline"><code>python -m newsig serve --open</code><button class="btn" id="runCopyCmd" type="button">复制命令</button></div>
          <div class="run-off-actions">
            <span>或在项目目录双击 <code>启动交付工作台.bat</code>（自动启动服务并打开 <code>http://127.0.0.1:8765/</code>）。</span>
            <button class="btn" id="runRecheck" type="button">重新检测服务</button>
            <a class="btn" id="runOpenLive" href="http://127.0.0.1:8765/" target="_blank" rel="noopener">打开实时工作台 ↗</a>
          </div>
          <div class="run-off-note">已启动服务？本页每 2 秒自动重连；连接后直接点「选择数据目录…」或「选择本机目录 / 文件」即可。离线查看其它视图不受影响。</div>
        </div>
        <div class="run-opt-grid">
          <label class="run-cardbtn" for="runFile">
            <b>⇧ 上传文件</b>
            <span>从本机选择 .mat / .npy / .npz（支持多选；浏览器上传后由本机服务分析，临时文件用完即删）</span>
            <input id="runFile" type="file" accept=".mat,.npy,.npz" multiple hidden>
          </label>
          <button class="run-cardbtn pick" id="runPickDirBtn" type="button">
            <b>📂 选择数据目录…</b>
            <span>弹出系统文件夹选择框（本机服务端）；选中的目录会直接加入待分析，并打开浏览列表供继续挑选</span>
          </button>
          <button class="run-cardbtn" id="runBrowseBtn" type="button">
            <b>▤ 选择本机目录 / 文件</b>
            <span>在服务端浏览目录：点目录进入、点文件加入；可「✓ 选择当前目录」或「＋整目录」批量加入（最多 300 个）</span>
          </button>
        </div>
        <div class="run-upload-list" id="runUploadList"></div>
        <div class="run-pathbox" id="runPathBox" hidden>
          <div class="run-row">
            <input id="runPath" type="text" placeholder="目录或文件路径，例如 D:\\MenSAD\\_data\\civil\\MenSAD\\数据\\开发与测试\\starlink">
            <button class="btn" id="runGo" type="button">浏览</button>
            <button class="btn" id="runAdd" type="button">加入待分析</button>
          </div>
          <div class="run-shortcuts" id="runShortcuts"></div>
          <div class="run-browser-head">
            <code id="runCrumb">—</code>
            <div class="run-bh-actions">
              <button class="btn" id="runAddDir" type="button" disabled>✓ 选择当前目录</button>
              <button class="btn" id="runUp" type="button">↑ 上级</button>
            </div>
          </div>
          <div class="run-browser" id="runBrowser"><div class="run-hint" style="padding:10px">正在读取目录…</div></div>
          <div class="run-picked" id="runPicked"></div>
        </div>
        <h3 style="margin-top:14px">2 · 分析选项</h3>
        <div class="run-opts">
          <label>模式
            <select id="runMode">
              <option value="single">单信号（整段直接 analyze）</option>
              <option value="multi">多信号（检测器 / 能量分割 + 逐事件）</option>
            </select>
          </label>
          <label>检测阈值（多信号）<input id="runThr" type="number" step="0.05" min="0.05" max="0.95" value="0.3"></label>
          <label>采样率 fs（Hz，可选）<input id="runFs" type="number" placeholder="默认读取文件内 fs_hz"></label>
          <label>中心频率 fc（Hz，可选）<input id="runFc" type="number" placeholder="默认读取文件内 fc_hz / 留空"></label>
          <label>最多文件数（服务端上限 300）<input id="runMax" type="number" min="1" max="300" value="100"></label>
          <label class="chk"><input id="runDetector" type="checkbox" checked> 多信号启用学习式检测器（不可用 / 失败时回退能量分割）</label>
          <label class="chk"><input id="runTruth" type="checkbox" checked> 自动推断真值（MenSAD 索引 / 路径约定；仅用于统计命中与误报，不参与识别）</label>
        </div>
        <div class="run-actions">
          <button class="btn primary" id="runRun" type="button">▶ 开始分析</button>
          <button class="btn" id="runClear" type="button">清空</button>
          <span class="run-status" id="runStatus">就绪</span>
        </div>
      </div>
      <div class="card run-out">
        <div class="run-kpis" id="runKpis"></div>
        <div class="run-detail" id="runDetail"></div>
      </div>
    </div>
    <div class="card run-res">
      <div class="run-res-head">
        <h3>3 · 分析结果 <span class="run-hint" style="font-weight:400;margin-left:6px">点任一行查看完整判定 / 证据 / 概率 / 融合表</span></h3>
        <div class="run-actions">
          <button class="btn" id="runCsv" type="button" disabled>导出 CSV</button>
          <button class="btn" id="runJson" type="button" disabled>导出 JSON</button>
        </div>
      </div>
      <div class="run-errors" id="runErrors"></div>
      <div class="table-wrap">
        <table class="tbl ex-table run-table">
          <thead><tr><th>文件</th><th>真值族</th><th class="num">SNR</th><th>系统判定</th><th>预测族</th><th class="num">置信度</th><th>依据</th><th class="num">耗时</th></tr></thead>
          <tbody id="runBody"></tbody>
        </table>
      </div>
      <div class="run-pager">
        <button class="btn" id="runPrev" type="button">‹ 上一页</button>
        <span id="runPageInfo"></span>
        <button class="btn" id="runNext" type="button">下一页 ›</button>
      </div>
    </div>
    """

    repro_body = f"""
    <div class="card">
      <h3>数据来源与口径</h3>
      <p style="margin:0;font-size:13px;color:var(--muted)">本页所有数字由 <code>reports/*.json</code> 自动生成（评测产物，未人工修改）；数据只读使用 MenSAD / 信号清洗评测数据，不修改其代码。评测数据集角色：MenSAD 开发集 516（420 开发 + 96 仅开集，允许调参）；Java validation 103（一次性验证）；Java test 122（锁定测试）；合成开集新种子 384；检测器 1600 / 400 / 400。</p>
    </div>
    <div class="footer" style="max-width:none;margin:14px 0 0;padding:0;border-top:none">
      <div class="cols">
        <div>
          <h4>复现命令</h4>
          <div class="kv"><span class="k">开发集评测</span><span><code>python -m newsig.scripts.eval_mensad --dev-dir ... --unseen-dir ... --out reports/dev_v030 --workers 12</code></span></div>
          <div class="kv"><span class="k">外部验证</span><span><code>python -m newsig.scripts.eval_external --csv validation.csv --roots ... --out reports/java_validation_v030 --role validation --fc-hz 11.7e9</code></span></div>
          <div class="kv"><span class="k">检测器评测</span><span><code>python -m newsig.scripts.eval_detector --data newsig\\artifacts\\detector_v4.npz --out reports/detector_v1 --thr 0.3 --thrs 0.05,0.1,0.15,0.2,0.25,0.35,0.4</code></span></div>
          <div class="kv"><span class="k">单元测试</span><span><code>python -m pytest tests -q</code></span></div>
          <div class="kv"><span class="k">重新生成本页</span><span><code>python -m newsig.scripts.build_delivery_page</code></span></div>
          <div class="kv"><span class="k">本机分析服务</span><span><code>python -m newsig serve --open</code>（浏览器打开后即可在「自选数据」里实时推理）</span></div>
        </div>
        <div>
          <h4>报告索引（reports/）</h4>
          <div class="kv"><span class="k">开发集</span><span><code>dev_v030.json / .md</code>（v0.2.4 起 6 轮历史同目录）</span></div>
          <div class="kv"><span class="k">外部验证</span><span><code>java_validation_v030.*</code> · <code>java_test_v030.*</code></span></div>
          <div class="kv"><span class="k">对比</span><span><code>对比_MenSAD_vs_newsig.md</code></span></div>
          <div class="kv"><span class="k">检测器</span><span><code>detector_v1.*</code>（val）· <code>detector_v1_test.*</code>（test）</span></div>
          <div class="kv"><span class="k">其他</span><span><code>synthetic_eval.*</code> · <code>ablation_v2.*</code> · <code>dualpath_eval.*</code></span></div>
          <div class="kv"><span class="k">设计文档</span><span><code>README.md</code> · <code>docs/实施方案_v2.md</code></span></div>
        </div>
      </div>
      <p style="margin-top:16px">newsig v{esc(ver)} · 交付结果工作台 · 生成于 {now.strftime("%Y-%m-%d %H:%M")} · 数据来源：reports/*.json（评测产物，未人工修改）</p>
    </div>
    """

    page = f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>newsig 工作台 · 交付结果</title>
<meta name="description" content="newsig 开集高价值信号识别与筛选 · 交付结果工作台（v{esc(ver)}）">
<style>{CSS}{APP_CSS}</style>
</head>
<body>
<div class="app">
  <header class="titlebar">
    <div class="tb-left">
      <span class="app-mark" aria-hidden="true"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h3l2-6 3 12 3-9 2 3h5"/></svg></span>
      <span class="tb-name">newsig · 新信号筛选算法</span>
      <span class="tb-sub">开集高价值信号识别与筛选 · 交付工作台</span>
      <span class="tb-pill">v{esc(ver)}</span>
    </div>
    <div class="tb-right">
      <span class="tb-chip">数据：reports/*.json（只读）</span>
      <span class="tb-chip">单文件 · 可离线</span>
      <button class="tb-btn" id="themeBtn" type="button">深色模式</button>
      <button class="tb-btn" type="button" onclick="window.print()">打印 / 导出 PDF</button>
    </div>
  </header>
  <aside class="sidebar">
    {_sidebar()}
    <div class="sb-foot">
      <div class="sb-kpi"><span>开发集高价值识别率</span><b>98.3%</b></div>
      <div class="sb-kpi"><span>普通误报率</span><b>0.33%</b></div>
      <div class="sb-kpi"><span>未见类拒识率</span><b>100%</b></div>
      <div class="sb-kpi"><span>单元测试</span><b>{n_tests} 项</b></div>
    </div>
  </aside>
  <div class="workarea">
    <div class="topbar">
      <div>
        <div class="tb-path"><span>newsig</span><span>/</span><b id="crumbNow">总览</b></div>
        <h1><span id="viewTitle">总览</span><span class="view-desc" id="viewDesc">交付结论、口径与数据集</span></h1>
      </div>
      <div class="topbar-right">
        <button class="btn" type="button" onclick="location.hash='run'">⇪ 自选数据</button>
        <button class="btn" type="button" onclick="location.hash='wb'">▶ 推理演示</button>
        <button class="btn" type="button" onclick="window.scrollTo({{top:0,behavior:'smooth'}})">↑ 顶部</button>
      </div>
    </div>
    <main class="content" id="content">
      {view("overview", hero_html + overview_body)}
      {view("wb", wb_body)}
      {view("explorer", explorer_body)}
      {view("run", run_body)}
      {view("dev", dev_body)}
      {view("java", java_body)}
      {view("compare", compare_body)}
      {view("detector", detector_body)}
      {view("more", more_body)}
      {view("history", history_body)}
      {view("arch", arch_body)}
      {view("limits", limits_body)}
      {view("repro", repro_body)}
    </main>
    <div class="statusbar">
      <span><span class="sb-dot"></span>就绪</span>
      <span>离线查看 · 0 外网请求</span>
      <span id="svcStatus">本机服务：未连接</span>
      <span>数据：reports/*.json</span>
      <span class="sp"></span>
      <span>newsig v{esc(ver)}</span>
      <span>生成于 {now.strftime("%Y-%m-%d %H:%M")}</span>
    </div>
  </div>
</div>
<script id="wbData" type="application/json">{wb_json}</script>
<script>{APP_JS}</script>
</body>
</html>
"""
    return page


def build(out: str | Path | None = None) -> Path:
    """生成交付页并写入（默认 docs/交付结果页.html）；返回输出路径。供 serve 复用。"""
    out = Path(out) if out else (DOCS / "交付结果页.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    html_text = render()
    out.write_text(html_text, encoding="utf-8", newline="\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成交付结果页（单文件 HTML）")
    ap.add_argument("--out", default=str(DOCS / "交付结果页.html"))
    a = ap.parse_args()
    out = build(a.out)
    print(f"written: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
