"""生成交付工作台（单文件 HTML，数据驱动）→ docs/交付结果页.html

工作台不预置任何评测结果：页面打开后默认进入「自选数据」空态，只有用户上传 / 选择数据并点
「开始分析」后，结果与指标才由本次运行产生（结果总览 / 结果明细 / 推理演示均基于本次运行）；
「算法说明」仅展示方法与工程实现，不含评测数字。需要本机分析服务（newsig serve）做推理。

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
from newsig.taxonomy import HV9_HV_CLASSES, HV_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
TESTS = ROOT / "tests"
OUT_DEFAULT = DOCS / "交付结果页.html"

# 仅用于展示映射（不是评测结果）
FAMILY_ZH = {
    "entel_fm": "Entel DX544 25 kHz FM（高价值）",
    "starlink": "Starlink 卫星下行（高价值）",
    "link4a": "Link4A 数据链（高价值）",
    "link11": "Link11 数据链（高价值）",
    "link16": "Link16 数据链（高价值）",
    "link22": "Link22 数据链（高价值）",
    "havequick": "HaveQuick 跳频电台（高价值）",
    "spy1d": "SPY-1D 雷达（高价值）",
    "spy6": "SPY-6 雷达（高价值）",
    "ordinary_fm": "普通 FM（广播 / 对讲）",
    "ordinary_digital": "普通数字窄带 / GSM",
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
    "high_value_link4a": "高价值 · Link4A",
    "high_value_link11": "高价值 · Link11",
    "high_value_link16": "高价值 · Link16",
    "high_value_link22": "高价值 · Link22",
    "high_value_havequick": "高价值 · HaveQuick",
    "high_value_spy1d": "高价值 · SPY-1D",
    "high_value_spy6": "高价值 · SPY-6",
    "ordinary_ordinary_fm": "普通 · 普通 FM",
    "ordinary_ordinary_digital": "普通 · 普通数字",
    "ordinary_ordinary_ofdm": "普通 · 普通 OFDM",
    "ordinary_ordinary_tone": "普通 · 单 / 多音",
    "ordinary_ordinary_noise": "普通 · 白噪声",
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

FAMILY_SHORT = {
    "entel_fm": "Entel FM", "starlink": "Starlink", "fm_broadcast": "FM 广播", "fm_voice": "FM 对讲",
    "gsm": "GSM", "wifi": "WiFi", "tone": "单/多音", "noise": "噪声", "qpsk_wide": "宽带 QPSK",
    "link4a": "Link4A", "link11": "Link11", "link16": "Link16", "link22": "Link22",
    "havequick": "HaveQuick", "spy1d": "SPY-1D", "spy6": "SPY-6",
    "ordinary_fm": "普通 FM", "ordinary_digital": "普通数字", "ordinary_ofdm": "普通 OFDM",
    "ordinary_tone": "单/多音", "ordinary_noise": "白噪声", "ordinary_hard": "Ku QPSK",
    "unseen_ordinary_adsb": "ADS-B", "unseen_ordinary_ble": "BLE", "unseen_ordinary_lora": "LoRa",
}


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def test_count() -> int:
    """pytest 用例数：test_ 函数按 `@pytest.mark.parametrize` 字面量列表展开（与 `pytest` 收集数一致）。"""
    import ast

    n = 0
    for p in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
                continue
            mul = 1
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "parametrize"
                    and len(dec.args) >= 2
                ):
                    vals = dec.args[1]
                    if isinstance(vals, (ast.List, ast.Tuple)):
                        mul *= len(vals.elts)
            n += mul
    return n


def esc(s) -> str:
    return html.escape(str(s), quote=True)


# --------------------------------------------------------------------------- #
# 侧栏与视图
# --------------------------------------------------------------------------- #
ICONS = {
    "upload": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/></svg>',
    "grid": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
    "table": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 14h18M9 4v16"/></svg>',
    "play": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M10 8.5l6 3.5-6 3.5v-7z"/></svg>',
    "nodes": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><path d="M6.8 7.2l3.6 9M17.2 7.2l-3.6 9M7 6h10"/></svg>',
}

# (view_id, 侧栏标题, 顶栏副标题, 分组, 图标)
VIEW_SPEC = [
    ("run", "自选数据", "上传文件或选择本机目录 · 在本机完成推理 · 结果仅来自本次运行", "工作台", "upload"),
    ("overview", "结果总览", "本次运行的命中 / 漏检 / 误报 / 拒识与分布统计", "工作台", "grid"),
    ("explorer", "结果明细", "本次运行逐条判定 · 筛选、搜索与决策详情", "工作台", "table"),
    ("wb", "推理演示", "从本次运行结果中选一条样本 · 逐步展开分析流水线", "工作台", "play"),
    ("doc", "算法说明", "方法、设计原则与模块地图（不含评测数字）", "说明", "nodes"),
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
            f'<a class="sb-item" href="#/{vid}" data-view="{vid}">{ICONS.get(icon, "")}'
            f'<span>{esc(label)}</span></a>'
        )
    if cur is not None:
        out.append("</div>")
    return "".join(out)


def view(sec_id: str, body: str) -> str:
    """渲染一个应用视图（由侧栏路由切换，一次只显示一个 view）。"""
    return f'<section class="view section" id="{sec_id}">{body}</section>'


# --------------------------------------------------------------------------- #
# 静态 HTML 片段（列表、结果均由前端 JS 按「本次运行」动态生成）
# --------------------------------------------------------------------------- #
EMPTY_TPL = (
    '<div class="empty-state" id="{eid}">'
    '<div class="empty-ico">{ico}</div>'
    '<h3>{title}</h3>'
    '<p>{desc}</p>'
    '<button class="btn primary" type="button" data-goto="run">去「自选数据」选择数据 →</button>'
    '</div>'
)

RUN_BODY = r"""
<div class="note" style="margin-bottom:12px"><b>数据驱动：</b>本工作台不预置任何评测结果。请上传或选择数据，点「<b>▶ 开始分析</b>」后，结果与指标只反映<b>本次运行</b>；「结果总览」「结果明细」「推理演示」会基于本次运行填充，未运行时为空。默认识别口径为 <b>9 族高价值</b>（Link4A / Link11 / Link16 / Link22 / Starlink / HaveQuick / Entel DX544 25 kHz FM / SPY-1D / SPY-6）。</div>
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
<div class="run-grid">
  <div class="card run-src">
    <h3>1 · 选择数据</h3>
    <div class="run-svc" id="runSvc"><span class="sb-dot"></span> 正在连接本机分析服务…</div>
    <div class="run-opt-grid">
      <label class="run-cardbtn" for="runFile">
        <b>⇧ 上传文件</b>
        <span>从本机选择 .mat / .npy / .npz（支持多选，单文件 ≤ 1 GB；更大的文件请用下方「选择本机目录 / 文件」由服务端直读；上传后临时文件用完即删）</span>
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
        <input id="runPath" type="text" placeholder="目录或文件路径，例如 D:\新信号筛选算法\data\hv9_test 或 D:\MenSAD\_work\ds_preview">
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
    </div>
    <div class="run-picked-head">待分析清单</div>
    <div class="run-picked" id="runPicked"></div>
  </div>
  <div class="card run-opts-card">
    <h3>2 · 分析选项</h3>
    <div class="run-opts">
      <label>模式
        <select id="runMode">
          <option value="single">单信号（整段直接 analyze）</option>
          <option value="multi">多信号（检测器 / 能量分割 + 逐事件）</option>
        </select>
      </label>
      <label>识别口径
        <select id="runProfile">
          <option value="hv9" selected>9 族高价值（Link4A/Link11/Link16/Link22/Starlink/HaveQuick/Entel FM/SPY-1D/SPY-6）</option>
          <option value="hv9_standard">9 族·标准筛选（SNR ≥5 dB，仿真验证）</option>
          <option value="hv9_fusion">9 族·融合筛选（实验版）</option>
          <option value="hv9_clean">9 族·清洗数据增强（实验版，支持缺中心频率）</option>
          <option value="hv9_proto">9 族·协议仿真（Link4A=2FSK、Link22=QPSK，可区分高带两族）</option>
          <option value="civil">旧 MenSAD 民用口径（Entel FM / Starlink 高价值 + 9 类）</option>
        </select>
      </label>
      <label>检测阈值（多信号）<input id="runThr" type="number" step="0.05" min="0.05" max="0.95" value="0.3"></label>
      <label>采样率 fs（Hz，可选）<input id="runFs" type="number" placeholder="默认读取文件内 fs_hz"></label>
      <label>中心频率 fc（Hz，可选）<input id="runFc" type="number" placeholder="默认读取文件内 fc_hz / 留空"></label>
      <label>最多文件数（服务端上限 300）<input id="runMax" type="number" min="1" max="300" value="100"></label>
      <label class="chk"><input id="runDetector" type="checkbox" checked> 多信号启用学习式检测器（不可用 / 失败时回退能量分割）</label>
      <label class="chk"><input id="runTruth" type="checkbox" checked> 自动推断真值（数据集索引 / 路径约定；仅用于统计命中与误报，不参与识别）</label>
    </div>
    <div class="run-actions">
      <button class="btn primary" id="runRun" type="button">▶ 开始分析</button>
      <button class="btn" id="runClear" type="button">清空</button>
      <span class="run-status" id="runStatus">就绪</span>
    </div>
    <div class="run-errors" id="runErrors"></div>
  </div>
</div>
<div class="card run-res" id="runResCard">
  <h3>3 · 本次运行 <span class="run-hint" style="font-weight:400;margin-left:6px">结果只来自本次运行；完成后会自动跳到「结果总览」</span></h3>
  <div class="run-kpis" id="runKpis"></div>
  <div class="run-links" id="runLinks" hidden>
    <button class="btn primary" type="button" data-goto="overview">查看结果总览 →</button>
    <button class="btn" type="button" data-goto="explorer">逐条明细</button>
    <button class="btn" type="button" data-goto="wb">推理演示</button>
    <button class="btn" type="button" data-goto="doc">算法说明</button>
  </div>
</div>
"""

OV_BODY = (
    EMPTY_TPL.format(eid="ovEmpty", ico="▦", title="尚未运行分析",
                     desc="结果总览只展示<b>本次运行</b>的命中 / 漏检 / 误报 / 拒识与分布统计。请先到「自选数据」上传文件或选择本机目录，点「▶ 开始分析」。")
    + r"""
<div id="ovContent" hidden>
  <div class="card"><div class="ov-meta-row">
    <div class="ex-stats" id="ovMeta"></div>
    <div class="run-actions"><button class="btn" id="ovCsv" type="button">导出 CSV</button><button class="btn" id="ovJson" type="button">导出 JSON</button></div>
  </div></div>
  <div class="ov-kpis" id="ovKpis"></div>
  <div class="card">
    <h3>漏检与误报明细 <span class="run-hint" style="font-weight:400;margin-left:6px">仅统计有真值标注的样本</span></h3>
    <div id="ovErrors"></div>
  </div>
  <div class="grid g2">
    <div class="card"><h3>按 SNR 的高价值识别率</h3><div id="ovSnr"></div></div>
    <div class="card"><h3>判定依据分布（原因）</h3><div id="ovReasons"></div></div>
  </div>
  <div class="card"><h3>按真值族的明细</h3><div id="ovFamily"></div></div>
  <div class="grid g2">
    <div class="card"><h3>置信度分布</h3><div id="ovConf"></div></div>
    <div class="card"><h3>本次运行口径</h3>
      <ul class="doc-list">
        <li><b>唯一数据源</b>：所有卡片、表格与明细均来自本次运行（本机服务实时推理 + 你上传 / 选择的数据），不含任何预置评测数字。</li>
        <li><b>命中</b>：真值高价值且判为高价值（族需一致才算「命中（正确族）」）；<b>漏检</b>：真值高价值但未判为高价值。</li>
        <li><b>误报</b>：真值普通 / 噪声 / 未见类却被判为高价值；<b>拒识</b>：真值未见类且未判为高价值。</li>
        <li><b>识别口径</b>：默认 9 族高价值（Link4A / Link11 / Link16 / Link22 / Starlink / HaveQuick / Entel DX544 25 kHz FM / SPY-1D / SPY-6）；可在「自选数据 → 分析选项」切回旧 MenSAD 民用口径（Entel FM / Starlink）。</li>
        <li><b>未标注</b>：无法从数据集索引（dataset.json）或路径约定推断真值（如 high_value/、ordinary/、noise/、unseen_*）时，仅统计判定与证据，不计命中 / 误报率。</li>
        <li><b>SNR</b>：优先取数据索引 / 文件名约定；未提供时按「未知 SNR」汇总。</li>
        <li><b>证据不足 / 待复核</b>：一致性证据或类型校验不足、或高价值与普通族难以区分时的保守输出，建议人工复核。</li>
      </ul>
    </div>
  </div>
</div>
"""
)

EX_BODY = (
    EMPTY_TPL.format(eid="exEmpty", ico="▤", title="尚未运行分析",
                     desc="结果明细只列出<b>本次运行</b>的逐条判定。请先到「自选数据」上传文件或选择本机目录，点「▶ 开始分析」。")
    + r"""
<div id="exContent" hidden>
  <div class="card">
    <div class="ex-filters">
      <input id="exSearch" type="search" placeholder="搜索文件 / 真值 / 预测族 / 依据…" autocomplete="off">
      <select id="exTruth"><option value="">真值：全部</option></select>
      <select id="exSnr"><option value="">SNR：全部</option></select>
      <select id="exOutcome">
        <option value="">结果：全部</option>
        <option value="hit">高价值命中</option><option value="miss">漏检</option>
        <option value="fa">误报</option><option value="ord">正确判普通</option>
        <option value="unseen">未见拒识</option><option value="unknown">未标注</option>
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
</div>
"""
)

_WB_STEPS = [
    ("输入与分段", "读取单信号 IQ · 功率谱 / 时频图预处理"),
    ("特征提取", "88 维可解释特征：频段元信息 + 谱宏观（带宽 / 占用 / 平坦度 / 熵…）+ PSD 形状 + 包络 / 脉冲 + 时频跳频 + 梳状 CP + 调制指纹"),
    ("族分类", "GBDT 14 类：9 高价值（Link4A / Link11 / Link16 / Link22 / Starlink / HaveQuick / Entel FM / SPY-1D / SPY-6）+ 5 普通类"),
    ("规格可行集与阈值", "按 fc / fs 规格频段裁剪候选集（最多 14 类）→ 归一化取 pred；maxp < t_low 判证据不足（unknown_signal）"),
    ("规格一致性校验", "fc / fs 频段、带宽 b95、梳状 CP、跳频 / 脉冲结构、类型兼容；只降级不升级"),
    ("决策输出", "high_value_* / ordinary_* / unknown_signal / no_signal / evidence_insufficient + reason + 证据"),
]
_WB_STEPS_HTML = "".join(
    f'<div class="step"><span class="step-dot">{i}</span><div><div class="step-t">{esc(t)}</div>'
    f'<div class="step-d">等待运行</div></div></div>'
    for i, (t, _d) in enumerate(_WB_STEPS, 1)
)

WB_BODY = (
    EMPTY_TPL.format(eid="wbEmpty", ico="▶", title="尚未运行分析",
                     desc="推理演示只从<b>本次运行</b>的结果里选样本。请先到「自选数据」上传文件或选择本机目录，点「▶ 开始分析」。")
    + f"""
<div id="wbContent" class="wb-layout" hidden>
  <div class="card wb-list-card">
    <div class="wb-tools">
      <input id="wbSearch" type="search" placeholder="搜索样本 / 真值 / 预测 / 依据…" autocomplete="off">
      <div class="chips" id="wbChips"></div>
    </div>
    <div class="wb-list" id="wbList"></div>
    <div class="wb-list-foot" id="wbListHint">共 0 条</div>
  </div>
  <div class="card wb-run-card">
    <div class="wb-run-head">
      <div><div class="wb-file" id="wbFile">—</div><div class="wb-meta" id="wbMeta">从左侧选择一条样本</div></div>
      <div class="wb-run-right"><button class="btn primary" id="wbRun" type="button">▶ 运行分析</button></div>
    </div>
    <div class="wb-steps" id="wbSteps">{_WB_STEPS_HTML}</div>
    <div class="wb-result" id="wbResult"><div class="wb-hint">从左侧选择一条样本，点击「▶ 运行分析」查看完整决策链路</div></div>
    <div class="wb-status" id="wbStatus">就绪</div>
  </div>
</div>
"""
)

DOC_BODY = r"""
<div class="card"><div class="note"><b>说明：</b>本页仅说明方法与工程实现，<b>不含任何评测数字</b>。工作台的所有指标与逐条结果均来自你在「自选数据」中上传 / 选择并点「开始分析」后的本次运行；未运行前各结果视图为空。默认识别口径为 <b>9 族高价值</b>（Link4A / Link11 / Link16 / Link22 / Starlink / HaveQuick / Entel DX544 25 kHz FM / SPY-1D / SPY-6），可在「分析选项」切回旧 MenSAD 民用口径（Entel FM / Starlink）。</div></div>
<div class="card">
  <h3>高价值口径与 9 族规格</h3>
  <div class="table-wrap"><table class="tbl">
    <thead><tr><th>族</th><th>类型 / 调制</th><th>fs 采样率</th><th>fc 中心频率</th><th>结构化判据（摘要）</th></tr></thead>
    <tbody>
      <tr><td>Link4A</td><td>窄带数字 1200–2400 Bd</td><td>200 kHz</td><td>225–400 MHz / 2–60 MHz</td><td>b95 窄带、平坦谱、无梳状 CP；数据中 50% 落在低带</td></tr>
      <tr><td>Link11</td><td>窄带数字 75–600 Bd</td><td>200 kHz</td><td>225–400 MHz / 2–60 MHz</td><td>b95 最窄（亚 kHz–数 kHz）；低带 / 高带各半</td></tr>
      <tr><td>Link16</td><td>跳频 500–8000 hop/s，2–16 信道</td><td>10 MHz</td><td>960–1215 MHz</td><td>高跳速；短时频谱峰轨迹跳变、占用带宽 ≈ fs</td></tr>
      <tr><td>Link22</td><td>窄带数字 1200–2400 Bd</td><td>200 kHz</td><td>225–400 MHz / 2–60 MHz</td><td>与 Link4A 在生成器口径下同带同参数，高带样本天然与 Link4A 不可分</td></tr>
      <tr><td>Starlink</td><td>宽带 OFDM</td><td>100 MHz</td><td>10.7–20.2 GHz</td><td>宽带（≈100 MHz）、梳状 CP、多子载波</td></tr>
      <tr><td>HaveQuick</td><td>跳频 50–500 hop/s，3–5 信道</td><td>2 MHz</td><td>225–400 MHz</td><td>低跳速、跳频信道数少、峰轨迹跳变稀疏</td></tr>
      <tr><td>Entel DX544 25 kHz FM</td><td>窄带调频（话/密，25 kHz 信道）</td><td>200 kHz</td><td>136–174 MHz / 100–200 MHz</td><td>窄带、包络平稳、带宽 / 频偏特征；与普通 FM 靠频段区分</td></tr>
      <tr><td>SPY-1D</td><td>脉冲雷达（线性调频脉冲）</td><td>50 MHz</td><td>2.3–3.7 GHz</td><td>脉冲数 / 脉宽 / PRI、包络起伏；低占空比</td></tr>
      <tr><td>SPY-6</td><td>脉冲雷达（宽带线性调频）</td><td>100 MHz</td><td>2.3–3.7 GHz</td><td>宽带脉冲、脉内调频、脉冲包络</td></tr>
      <tr><td>普通类（非高价值）</td><td>FM 广播 / 窄带数字 / OFDM / 单音 / 噪声</td><td>0.2–20 MHz</td><td>87.5–108 MHz、890–2483 MHz、2–60 MHz 等</td><td>按频段与形态归为普通；误判为高价值即计误报</td></tr>
      <tr><td>未见类</td><td>未知 / 未参与训练形态</td><td>—</td><td>—</td><td>按规格可行集与置信度拒识（未判为高价值）</td></tr>
    </tbody>
  </table></div>
  <p class="hint">规格来源：<code>newsig/data/family_specs.json</code>（与数据生成要求 <code>family_specs.json</code> 一致）；生成器：<code>newsig/data/gen_hv9.py</code>（20 ms、SNR −15/−10/−5/0 dB、无噪 / 有噪）。fc/fs 来自数据文件或数据集索引，不凭空假定。</p>
</div>
<div class="card">
  <h3>处理流程（单条信号，9 族口径）</h3>
  <div class="flow">
    <div class="flow-step"><div class="f-no">01</div><div class="f-title">输入与分段</div><div class="f-desc">单信号 analyze(iq, fs, fc, profile="hv9" / "hv9_proto" / "hv9_clean" / "hv9_fusion")；多信号：能量分割 / CenterNet-lite 检测器 + 匈牙利跟踪；元信息（fs/fc/snr/真值）来自文件或数据索引</div></div>
    <div class="flow-step"><div class="f-no">02</div><div class="f-title">特征提取</div><div class="f-desc">88 维可解释特征：元信息 + 谱宏观（b95 / 带宽 / flatness / 音调 / 调频线宽…18 维）+ PSD 形状（峰均差 / 偏度 / 熵 / 占据…21 维）+ 包络（脉冲 / 占空 / 峰值…13 维）+ 时频结构（跳频速率 / 信道数 / 活跃度…12 维）+ 梳状 CP（14 维）+ 调制指纹（c2 / c4 / 峰间距 / 峰比…6 维）</div></div>
    <div class="flow-step"><div class="f-no">03</div><div class="f-title">族分类</div><div class="f-desc">GBDT 14 类（9 高价值 + 5 普通：普通 FM / 数字 / OFDM / 单音 / 噪声）→ 概率分布</div></div>
    <div class="flow-step"><div class="f-no">04</div><div class="f-title">规格可行集与阈值</div><div class="f-desc">fc/fs 频段规则 + 形态结构校验求可行候选集；Top1 不在可行集或置信度低于阈值 → 未知 / 证据不足（开集与保守拒识）</div></div>
    <div class="flow-step"><div class="f-no">05</div><div class="f-title">规格一致性校验</div><div class="f-desc">频段、带宽 b95、梳状 CP comb_sig1、跳频信道数、脉冲结构、类型兼容；硬约束 / 软降级，只降级不升级</div></div>
    <div class="flow-step"><div class="f-no">06</div><div class="f-title">决策输出</div><div class="f-desc">high_value_&lt;族&gt; / ordinary_&lt;普通族&gt; / unknown_signal（未知 / 证据不足）/ evidence_insufficient + reason + 证据</div></div>
    <div class="flow-step"><div class="f-no">07</div><div class="f-title">旧口径（兼容）</div><div class="f-desc">profile="civil" 保留原 39 维特征 + GBDT 9 类 + 共形预测集 + 一致性融合 + ACI，用于 MenSAD 民用数据与历史对比</div></div>
  </div>
</div>
<div class="card">
  <h3>设计原则</h3>
  <div class="grid g3">
    <div class="note"><div class="n-title">证据可审计</div>每个结论都附带 reason 与特征证据（频段、b95、comb_sig1、跳频 / 脉冲 / 平坦度等），可逐条核对与追溯。</div>
    <div class="note"><div class="n-title">只降级不升级</div>模型可过度自信，但证据不匹配时只能压置信度 / 降为不确定，不允许规则把低分抬成高价值。</div>
    <div class="note"><div class="n-title">先验来自规格而非硬编码</div>fc/fs 频段规则、带宽 / CP / 结构区间均来自数据生成规格，用验证集校准阈值；数据分布变化时重新校准。</div>
    <div class="note"><div class="n-title">阈值是数据产物</div>分类模型与置信度阈值、规格规则由验证集输出标定；策略只收紧不放松（训练 / 验证 / 测试 / 预览分离）。</div>
    <div class="note"><div class="n-title">特征为主、神经按需</div>88 维可解释特征 + GBDT 快且稳（单条 ≈0.2 s）；双路 CNN 可对比路径，CenterNet-lite 用于多信号检测。</div>
    <div class="note"><div class="n-title">口径与边界显式</div>同一份数据可切换 hv9 / hv9_proto / civil，实验版另有 hv9_clean / hv9_fusion（需本地模型）；协议仿真假设、生成器口径与真实采集差异、族间天然混淆（如 Link4A / Link22）直接写入边界。</div>
  </div>
</div>
<div class="card">
  <h3>模块地图</h3>
  <div class="table-wrap"><table class="tbl">
    <thead><tr><th>层</th><th>模块</th><th>层</th><th>模块</th></tr></thead>
    <tbody>
      <tr><td>9 族</td><td><code>features/hv9.py</code>（88 维）· <code>hv9/rules.py</code>（fc/fs、结构、类型校验、类型先验）· <code>hv9/analyzer.py</code>（analyze_hv9 / HV9Analyzer / HV9Policy / 协议与温度）· <code>hv9/metrics.py</code> · <code>hv9/sigmf.py</code> · <code>data/family_specs.json</code> · <code>data/gen_hv9.py</code></td><td>脚本</td><td><code>build_hv9_features</code> / <code>train_hv9</code>（含训练与 val/test/preview 评测、阈值标定）· <code>eval_hv9_external</code> / <code>eval_real</code> / <code>calibrate_hv9</code>（真实数据复评与重标）· <code>train</code> / <code>eval_mensad</code> / <code>serve</code> · <code>build_delivery_page</code></td></tr>
      <tr><td>旧口径</td><td><code>features/base.py</code>（39 维）· <code>spectrum.py</code> · <code>comb.py</code>（梳状 CP）· <code>lagprofile.py</code> · <code>models/family.py</code> · <code>conformal.py</code> · <code>openset.py</code> · <code>ltt.py</code></td><td>检测·跟踪</td><td><code>detect/multi.py</code> 能量分割 · <code>detector.py</code> CenterNet-lite · <code>tracker.py</code> · <code>stream.py</code></td></tr>
      <tr><td>决策</td><td><code>decision/consistency.py</code> · <code>policy.py</code> · <code>audit.py</code> · <code>online.py</code> ACI；<code>hv9/analyzer.py</code> 内置规格校验 + 阈值决策</td><td>数据 / 评测</td><td><code>data/synth.py</code> · <code>augment.py</code> · <code>multisig.py</code>；<code>hv9/metrics.py</code>（验收指标 + 族间混淆）· <code>eval/metrics.py</code>（Wilson CI）</td></tr>
    </tbody>
  </table></div>
</div>
<div class="card">
  <h3>使用边界</h3>
  <ul class="doc-list">
    <li><b>结果只反映本次输入</b>：本次运行的指标取决于你提供的数据（生成器、采集链路、驻留时长、SNR 分布、标注方式）；换数据后请重新评估，不要外推。</li>
    <li><b>未标注不计算命中 / 误报率</b>：无法从数据集索引（dataset.json）或路径约定推断真值时，只给出判定、证据与分布；命中 / 漏检 / 误报 / 拒识统计需要真值标注。</li>
    <li><b>已知难点</b>：Link4A 与 Link22 在生成器口径下同带同参数（高带样本天然不可分）；v0.4.0 协议仿真口径（Link4A=2FSK、Link22=QPSK）下已可区分（测试集 Link22 精确 93.8%，可分辨型号正确率 99.4%）；−15 dB 下跳频 / 脉冲类与窄带低 SNR 互判仍是短板；未见类与已知类相似时更保守（未知 / 证据不足）。</li>
    <li><b>合成数据评测与真实数据</b>：当前 9 族识别率基于生成器口径（20 ms、4 档 SNR）；真实录制数据与独立验证集到位后需复测（生成器口径与真实采集链路可能不同）。真实数据复评与重标流程见 docs/真实数据复评与重标.md（<code>eval_hv9_external</code> / <code>eval_real</code> / <code>calibrate_hv9</code>，写 sidecar 不覆盖主策略）；本机暂无真实录制数据。</li>
    <li><b>实验版（hv9_clean / hv9_fusion）未过自动发布验收</b>：缺频/短片场景的普通误收仍高于 1% 目标；<code>hv9_fusion</code> 九族缺频误收 6.25%（10/160）、未见普通缺频待复核 39/96，现场样本标注须逐段核实；默认口径仍为 9 族高价值。</li>
    <li><b>不替代人工复核与认证级评测</b>：本工作台用于初筛与证据审计；认证级结论需要独立验证集、真实录制数据与更大样本量。</li>
  </ul>
</div>
<div class="card">
  <h3>运行与复现</h3>
  <div class="table-wrap"><table class="tbl">
    <thead><tr><th>用途</th><th>命令 / 入口</th></tr></thead>
    <tbody>
      <tr><td>启动本机分析服务（推荐）</td><td><code>python -m newsig serve --open</code>；或双击项目根目录 <code>启动交付工作台.bat</code>；桌面版 <code>启动桌面版.bat</code></td></tr>
      <tr><td>单条命令行识别（9 族口径）</td><td><code>python -m newsig detect &lt;文件&gt; --profile hv9</code></td></tr>
      <tr><td>协议仿真口径（Link4A=2FSK、Link22=QPSK）</td><td><code>python -m newsig detect &lt;文件&gt; --profile hv9_proto</code></td></tr>
      <tr><td>多信号混合识别</td><td><code>python -m newsig multi &lt;文件&gt; --profile hv9</code></td></tr>
      <tr><td>生成 9 族合成数据</td><td><code>python -m newsig.data.gen_hv9 --out data\hv9_train --per-snr 40 --seed 1001</code></td></tr>
      <tr><td>提取特征 / 训练与评测（9 族）</td><td><code>python -m newsig.scripts.build_hv9_features</code>；<code>python -m newsig.scripts.train_hv9</code>（训练、阈值标定并写出 <code>reports/hv9_*</code>）；协议仿真加 <code>--protocol</code></td></tr>
      <tr><td>九族融合筛选实验版（v0.5.0）</td><td><code>python -m newsig.scripts.train_fusion</code>（训练 → <code>hv9_fusion.pkl</code>）/ <code>--test</code> 回归；<code>detect &lt;文件&gt; --profile hv9_fusion</code>；需本地 <code>hv9_clean.pkl</code>、<code>hv9_feats</code>、<code>cleaning.npz</code></td></tr>
      <tr><td>真实数据复评与重标（v0.4.0）</td><td><code>python -m newsig.scripts.eval_hv9_external --src &lt;数据集或 SIGMF 目录&gt; --out reports\real_eval</code>；<code>python -m newsig.scripts.eval_real --dir &lt;录制目录&gt; --out reports\real_eval</code>；<code>python -m newsig.scripts.calibrate_hv9 --src &lt;标注数据&gt; --apply</code></td></tr>
      <tr><td>旧口径（MenSAD 民用）</td><td><code>python -m newsig detect &lt;文件&gt;</code>（默认 <code>--profile civil</code>）；评测见 <code>eval_mensad</code></td></tr>
      <tr><td>单元测试</td><td><code>python -m pytest tests -q</code></td></tr>
      <tr><td>重新生成本页</td><td><code>python -m newsig.scripts.build_delivery_page</code></td></tr>
    </tbody>
  </table></div>
  <p class="hint">推理使用 <code>newsig/artifacts</code> 下的预训练产物（<code>hv9_family.pkl</code> / <code>hv9_policy.json</code> 为 9 族口径；<code>family_v1.pkl</code> / <code>policy_v2.json</code> 为旧民用口径）。<code>reports/</code> 中的历史评测报告仅作离线参考，不作为本页或本次运行的依据。数据只读使用 MenSAD / 信号清洗，不修改其代码。</p>
</div>
"""

# 应用外壳相关样式之外的新增样式（结果总览 / 空态 / 算法说明等）
EXTRA_CSS = r"""
/* ================= 数据驱动工作台补充样式 ================= */
[hidden]{display:none!important}
.empty-state{border:1px dashed var(--line);background:var(--surface);border-radius:14px;padding:46px 26px;text-align:center;display:flex;flex-direction:column;align-items:center;gap:8px}
.empty-ico{width:52px;height:52px;border-radius:14px;background:var(--chip);color:var(--brand);display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:800}
.empty-state h3{font-size:17px;margin:6px 0 0}
.empty-state p{max-width:560px;margin:0 0 8px;font-size:13px;color:var(--muted);line-height:1.8}
.ov-kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:0 0 12px}
.ov-kpi{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:11px 13px;display:flex;flex-direction:column;gap:1px}
.ov-kpi span{font-size:11.5px;color:var(--muted);font-weight:600}
.ov-kpi b{font-size:23px;font-weight:800;font-variant-numeric:tabular-nums;letter-spacing:-.02em;line-height:1.25}
.ov-kpi i{font-style:normal;font-size:11px;color:var(--muted);line-height:1.5}
.ov-kpi.good b{color:var(--good)}.ov-kpi.bad b{color:var(--bad)}.ov-kpi.warn b{color:var(--warn)}
.ov-meta-row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.ov-meta-row .ex-stats{margin:0}
.ov-meta-row .ex-stats b{color:var(--ink)}
.run-links{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px}
.run-picked-head{font-size:12px;font-weight:700;color:var(--muted);letter-spacing:.03em;margin:14px 0 2px}
.run-res{margin-top:14px}
.run-res .run-kpis{grid-template-columns:repeat(6,1fr);margin-bottom:0}
.run-res .run-errors{margin-top:8px}
.run-opts-card .run-errors{margin-top:8px}
.err-list{display:flex;flex-direction:column;gap:8px}
.err-row{display:flex;align-items:flex-start;gap:8px;flex-wrap:wrap;border:1px solid var(--line);border-radius:10px;background:var(--surface-2);padding:9px 11px;font-size:12.5px}
.err-row code{font-family:"Cascadia Code",Consolas,monospace;font-size:11.5px;background:var(--surface);border:1px solid var(--line);border-radius:5px;padding:1px 5px;word-break:break-all}
.err-detail{flex:1 1 320px;color:var(--muted);line-height:1.7}
.doc-list{margin:0;padding-left:20px;font-size:13px;color:var(--muted);line-height:1.9}
.doc-list li{margin:4px 0}
.doc-list b{color:var(--ink)}
.sb-note{font-size:10.5px;color:var(--muted);padding:4px 6px 2px;text-align:center;letter-spacing:.02em}
@media (max-width:1100px){.ov-kpis{grid-template-columns:repeat(3,1fr)}.run-res .run-kpis{grid-template-columns:repeat(3,1fr)}}
@media (max-width:700px){.ov-kpis{grid-template-columns:repeat(2,1fr)}.run-res .run-kpis{grid-template-columns:repeat(2,1fr)}}
@media print{.empty-state,.run-links{display:none!important}}
"""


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

/* ================= 桌面版（?app=1）：原生窗口内运行 ================= */
body.app-mode #runOpenLive{display:none!important}
body.app-mode #runOffline{display:none!important}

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
  var IS_APP=/[?&]app=1(?:&|$)/.test(location.search);
  if(IS_APP){
    try{ document.body.classList.add('app-mode'); }catch(e){}
    var _chipMode=document.getElementById('chipMode'); if(_chipMode) _chipMode.textContent='桌面版 · 本机离线';
    var _sbNet=document.getElementById('sbNet'); if(_sbNet) _sbNet.textContent='本地桌面应用 · 0 外网请求';
  }
  var themeBtn=document.getElementById('themeBtn');
  if(themeBtn){ themeBtn.addEventListener('click',function(){ var t=root.getAttribute('data-theme')==='dark'?'light':'dark'; applyTheme(t); try{ localStorage.setItem('newsig-theme',t); }catch(e){} }); }

  var REASON_ZH={}, FAMILY_ZH={}, FAMILY_SHORT={}, HV={civil:[],hv9:[]};
  var metaEl=document.getElementById('metaData');
  if(metaEl){ try{ var mt=JSON.parse(metaEl.textContent); REASON_ZH=mt.reason||{}; FAMILY_ZH=mt.family||{}; FAMILY_SHORT=mt.short||{}; if(mt.hv) HV=mt.hv; }catch(e){} }

  var VIEWS={
    run:{t:'自选数据',d:'上传文件或选择本机目录 · 在本机完成推理 · 结果仅来自本次运行'},
    overview:{t:'结果总览',d:'本次运行的命中 / 漏检 / 误报 / 拒识与分布统计'},
    explorer:{t:'结果明细',d:'本次运行逐条判定 · 筛选、搜索与决策详情'},
    wb:{t:'推理演示',d:'从本次运行结果中选一条样本 · 逐步展开分析流水线'},
    doc:{t:'算法说明',d:'方法、设计原则与模块地图（不含评测数字）'}
  };

  function esc(s){ return String(s==null?'':s).replace(/[&<>"']/g,function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function famShort(k){ return FAMILY_SHORT[k]||FAMILY_ZH[k]||k||'—'; }
  function fmtBw(khz){ if(khz==null) return '—'; return khz>=1000 ? (khz/1000).toFixed(1)+' MHz' : khz.toFixed(1)+' kHz'; }
  function fmtPct(x){ return (x*100).toFixed(1)+'%'; }
  function tlTxt(tl){ return tl==='high_value'?'高价值':tl==='ordinary'?'普通':tl==='noise'?'噪声':tl==='unseen'?'未见类':tl==='unknown'?'未标注':(tl||'未标注'); }
  function fmtNum(v,n){ if(v==null||isNaN(v)) return '—'; return Number(v).toFixed(n); }

  function isHV9(r){ return ['hv9','hv9_proto','hv9_clean','hv9_fusion','hv9_standard'].indexOf(r.prof)>=0; }
  function profileLabel(p){ return p==='hv9_standard'?'9 族·标准筛选':p==='hv9_fusion'?'9 族·融合筛选':p==='hv9_clean'?'9 族·清洗数据增强':p==='hv9'?'9 族高价值':(p==='hv9_proto'?'9 族·协议仿真':'旧民用口径'); }
  function outcome(r){
    if((['hv9_clean','hv9_fusion'].indexOf(r.prof)>=0)&&!r.hv&&['unknown_signal','evidence_insufficient'].indexOf(r.reason)>=0&&r.tl!=='high_value') return {t:'待复核',s:'复核',c:'warn'};
    if(r.tl==='unknown'||!r.tl) return {t:'未标注',s:'未标注',c:'neutral'};
    if(r.tl==='high_value'){ if(!r.hv) return {t:'漏检',s:'漏检',c:'bad'}; return r.fam===r.t ? {t:'命中（正确族）',s:'命中',c:'good'} : {t:'命中（族错）',s:'族错',c:'warn'}; }
    if(r.tl==='unseen'){ return r.hv ? {t:'误报（未见类）',s:'误报',c:'bad'} : {t:'正确拒识',s:'拒识',c:'good'}; }
    if(r.tl==='noise'){ return r.hv ? {t:'误报',s:'误报',c:'bad'} : {t:'正确判普通',s:'普通',c:'good'}; }
    return r.hv ? {t:'误报',s:'误报',c:'bad'} : {t:'正确判普通',s:'普通',c:'good'};
  }
  function verdict(r){
    if(r.hv) return {t:'高价值 · '+famShort(r.fam), c:'good'};
    if(r.reason==='no_signal') return {t:'无信号（判为噪声）', c:'neutral'};
    if(r.reason==='unknown_signal') return isHV9(r)?{t:'未知 / 证据不足', c:'warn'}:{t:'未知 / 开集拒识', c:'warn'};
    if((r.reason||'').indexOf('evidence_insufficient')===0) return {t:'证据不足', c:'warn'};
    if((r.reason||'').indexOf('undetermined')===0) return {t:'不确定 / 待复核', c:'warn'};
    if((r.reason||'').indexOf('ordinary_')===0) return {t:'普通 · '+famShort(r.pred), c:'neutral'};
    return {t:REASON_ZH[r.reason]||r.reason||'—', c:'neutral'};
  }
  function reasonLabel(r){
    if(r.hv) return '高价值 · '+famShort(r.fam);
    if(r.reason==='no_signal') return '无信号（判为噪声）';
    if(r.reason==='unknown_signal') return isHV9(r)?'未知 / 证据不足':'未知 / 开集拒识';
    if((r.reason||'').indexOf('evidence_insufficient')===0) return '证据不足';
    if((r.reason||'').indexOf('undetermined')===0) return '不确定 / 待复核';
    if((r.reason||'').indexOf('ordinary_')===0) return '普通 · '+famShort(r.pred);
    return REASON_ZH[r.reason]||r.reason||'其他';
  }
  function topProbs(r,n){ return Object.keys(r.probs||{}).map(function(k){ return [k,r.probs[k]]; }).sort(function(a,b){ return b[1]-a[1]; }).slice(0,n||4); }
  function probsBars(r,n){
    var arr=topProbs(r,n||4); var mx=Math.max.apply(null,arr.map(function(p){return p[1];}).concat([0.0001]));
    if(!arr.length) return '<div class="hint">无类别概率</div>';
    var hvlist=isHV9(r)?(HV.hv9||[]):(HV.civil||[]);
    return arr.map(function(p){
      var hv=(hvlist.indexOf(p[0])>=0)?'hv':'';
      return '<div class="pb-row"><span class="pb-name" title="'+esc(famShort(p[0]))+'">'+esc(famShort(p[0]))+'</span>'+
        '<span class="pb-track"><i class="'+hv+'" style="width:'+Math.max(2,p[1]/mx*100)+'%"></i></span>'+
        '<span class="pb-val">'+p[1].toFixed(4)+'</span></div>';
    }).join('');
  }
  function badShort(s){
    s=String(s||'');
    if(s.indexOf('b95')===0) return 'b95 超';
    if(s.indexOf('comb_sig1')===0) return 'sig1 不足';
    if(s.indexOf('comb_sig')===0) return 'sig 不足';
    if(s.indexOf('fs_hz')===0) return 'fs 不符';
    if(s.indexOf('fc_hz')===0) return 'fc 不符';
    if(s.indexOf('n_channels')===0) return '信道数不符';
    if(s.indexOf('hop_rate')===0) return '跳频不符';
    if(s.indexOf('pulse')===0) return '脉冲不符';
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
    var v=verdict(r), o=outcome(r), ev=''; var hv9=isHV9(r);
    function chip(k,val){ ev+='<span class="ev"><b>'+k+'</b>'+val+'</span>'; }
    chip('b95', fmtBw(r.b95));
    if(hv9){
      chip('bw_band', fmtBw(r.bw));
      chip('flatness', fmtNum(r.flat,3));
      chip('snr_est', (r.snr_est!=null? r.snr_est.toFixed(2)+' dB':'—'));
      chip('comb_sig1', (r.cs1!=null? r.cs1.toFixed(2)+'σ':'—'));
      chip('comb_ok', r.pok?'通过':'未通过');
      chip('psd_excess', (r.pex!=null? r.pex.toFixed(1)+' dB':'—'));
      chip('hop_rate', (r.hop!=null? r.hop.toFixed(1)+' Hz':'—'));
      chip('hop_n_chan', fmtNum(r.hnc,1));
      chip('pulse_n', fmtNum(r.pn,1));
      chip('pulse_w', (r.pw!=null? (r.pw*1000).toFixed(1)+' µs':'—'));
    } else {
      chip('snr_est', (r.snr_est!=null? r.snr_est.toFixed(2)+' dB':'—'));
      chip('comb_sig1', (r.cs1!=null? r.cs1.toFixed(2)+'σ':'—'));
      chip('comb_sig', (r.cs!=null? r.cs.toFixed(2)+'σ':'—'));
      chip('comb_sig_top3', (r.cs3!=null? r.cs3.toFixed(2)+'σ':'—'));
      chip('kflat', (r.kflat!=null? r.kflat.toFixed(3):'—'));
      chip('p_combined', (r.pcomb!=null? r.pcomb.toFixed(4):'—'));
      chip('p_maxprob', (r.pmax!=null? r.pmax.toFixed(4):'—'));
      chip('is_unknown', r.unk?'true':'false');
    }
    chip('stratum', esc(r.stratum||'—'));
    chip('耗时', (r.el!=null? r.el.toFixed(2)+' s':'—'));
    var pset=(r.pset||[]).map(function(k){ return '<span class="pill neutral">'+esc(famShort(k))+'</span>'; }).join(' ');
    var truthTxt=r.t?esc(famShort(r.t)):'未标注';
    var right = hv9
      ? '<div><div class="res-col-t">规则可行候选集（'+(r.pset||[]).length+' 类）</div><div class="pset">'+(pset||'<span class="hint">—</span>')+'</div>'+
        '<div class="res-col-t" style="margin-top:12px">规格校验</div>'+
        ((r.cbad&&r.cbad.length)? '<div class="hint warn-txt">未通过：'+esc(r.cbad.join('；'))+'</div>' : '<div class="hint">通过（fc/fs 频段规则、带宽 / 梳状 CP / 结构 / 类型校验均满足）</div>')+'</div>'
      : '<div><div class="res-col-t">共形预测集（'+(r.pset||[]).length+' 类）</div><div class="pset">'+(pset||'<span class="hint">—</span>')+'</div>'+
        '<div class="res-col-t" style="margin-top:12px">一致性 / 融合证据</div>'+fusionTable(r)+'</div>';
    return ''+
    '<div class="res-head">'+
      '<div><div class="res-kicker">系统判定</div>'+
      '<div class="res-verdict"><span class="vdot '+v.c+'"></span><span class="vtext">'+esc(v.t)+'</span><span class="eval-chip '+o.c+'">'+esc(o.t)+'</span></div>'+
      '<div class="res-sub"><code>'+esc(r.reason)+'</code> · '+esc(REASON_ZH[r.reason]||'')+' · 真值 '+truthTxt+'（'+esc(tlTxt(r.tl))+(r.snr!=null?('，'+r.snr+' dB'):'')+'）</div>'+
      ((['hv9_clean','hv9_fusion'].indexOf(r.prof)>=0)?'<div class="res-sub">'+(r.route==='waveform'?'缺中心频率，使用波形模型':'完整输入，二次筛选')+((r.quality_flags||[]).indexOf('short')>=0?' · 短片':'')+(r.type_score!=null?' · 型号得分 '+r.type_score.toFixed(3):'')+'</div>':'')+'</div>'+
      '<div class="res-conf"><div class="res-conf-v">'+(r.conf!=null? r.conf.toFixed(3):'—')+'</div><div class="res-conf-l">置信度</div></div>'+
    '</div>'+
    '<div class="res-grid">'+
      '<div><div class="res-col-t">类别概率（Top 4）</div><div class="prob-bars">'+probsBars(r,4)+'</div>'+
        '<div class="res-col-t" style="margin-top:12px">证据摘要</div><div class="ev-grid">'+ev+'</div></div>'+
      right+
    '</div>'+
    '<details class="raw"><summary>查看原始结果 JSON（当前记录）</summary><pre>'+esc(JSON.stringify(r,null,1))+'</pre></details>';
  }
  function barRow(label, frac, text, cls){
    var p=Math.max(0,Math.min(100,(isFinite(frac)?frac:0)*100));
    return '<div class="bar-row"><span class="bar-label" title="'+esc(label)+'">'+esc(label)+'</span><div class="bar-track"><div class="bar-fill '+(cls||'')+'" style="width:'+p.toFixed(1)+'%"></div></div><span class="bar-val">'+esc(text)+'</span></div>';
  }
  function truthKey(r){ if(r.t) return r.t; var tl=r.tl||'unknown'; return tl==='unknown' ? 'unknown' : ('__'+tl); }
  function truthLabel(r){ if(r.t) return (FAMILY_ZH[r.t]||famShort(r.t)); if(r.tl==='unknown'||!r.tl) return '未标注'; return tlTxt(r.tl)+'（未分族）'; }

  /* ================= 本次运行结果（唯一数据源） ================= */
  var RUN={rows:[],errors:[],meta:null,sel:null,page:0,busy:false};
  var RUN_PAGE=50;
  function hasRun(){ return RUN.rows.length>0; }
  function aggregate(rows){
    var a={total:rows.length,hv:0,hit:0,hit_wrong:0,miss:0,fa:0,fa_unseen:0,ord:0,rej:0,unknown:0,
      truth_hv:0,truth_ord:0,truth_unseen:0,undet:0,nosig:0,conf_sum:0,conf_n:0,el_sum:0,el_n:0,
      snr:{},fam:{},reason:{},conf:[0,0,0,0,0,0,0,0,0,0],errs:[]};
    rows.forEach(function(r){
      var tl=(r.tl||'unknown');
      if(r.hv) a.hv++;
      if(r.conf!=null){ a.conf_sum+=(+r.conf||0); a.conf_n++; a.conf[Math.max(0,Math.min(9,Math.floor((+r.conf||0)*10)))]++; }
      if(r.el!=null){ a.el_sum+=(+r.el||0); a.el_n++; }
      if(tl==='high_value'){ a.truth_hv++; if(r.hv){ a.hit++; if(r.fam!==r.t) a.hit_wrong++; } else { a.miss++; a.errs.push(r); } }
      else if(tl==='ordinary'||tl==='noise'){ a.truth_ord++; if(r.hv){ a.fa++; a.errs.push(r); } else a.ord++; }
      else if(tl==='unseen'){ a.truth_unseen++; if(r.hv){ a.fa_unseen++; a.errs.push(r); } else a.rej++; }
      else { a.unknown++; }
      if(r.reason==='no_signal') a.nosig++;
      if((r.reason||'').indexOf('evidence_insufficient')===0 || (r.reason||'').indexOf('undetermined')===0) a.undet++;
      var sk=(r.snr==null?'未知':String(r.snr));
      var g=a.snr[sk]||(a.snr[sk]={n:0,truth_hv:0,hit:0,truth_ord:0,fa:0,truth_unseen:0,rej:0,unknown:0,hv:0});
      g.n++; if(r.hv) g.hv++;
      if(tl==='high_value'){ g.truth_hv++; if(r.hv) g.hit++; }
      else if(tl==='ordinary'||tl==='noise'){ g.truth_ord++; if(r.hv) g.fa++; }
      else if(tl==='unseen'){ g.truth_unseen++; if(r.hv) g.fa++; else g.rej++; }
      else { g.unknown++; }
      var fk=(tl==='unknown')?'__unknown':(r.t||('__'+tl));
      var gf=a.fam[fk]||(a.fam[fk]={n:0,tl:tl,t:r.t||null,hit:0,fa:0,rej:0,hv:0});
      gf.n++; if(r.hv) gf.hv++;
      if(tl==='high_value'){ if(r.hv) gf.hit++; }
      else if(tl==='ordinary'||tl==='noise'){ if(r.hv) gf.fa++; }
      else if(tl==='unseen'){ if(r.hv) gf.fa++; else gf.rej++; }
      var rk=reasonLabel(r);
      a.reason[rk]=(a.reason[rk]||0)+1;
    });
    return a;
  }
  function updateEmptyStates(){
    var has=hasRun();
    [['ovEmpty','ovContent'],['exEmpty','exContent'],['wbEmpty','wbContent']].forEach(function(p){
      var e=document.getElementById(p[0]), c=document.getElementById(p[1]);
      if(e) e.hidden=has; if(c) c.hidden=!has;
    });
  }

  /* ================= 结果总览 ================= */
  function snrLabel(k){ return k==='未知' ? '未知 SNR' : (k+' dB'); }
  function famConclusion(g){
    if(g.tl==='high_value'){ if(g.hit===g.n) return {t:'命中',c:'good'}; if(g.hit>0) return {t:'部分命中',c:'warn'}; return {t:'漏检',c:'bad'}; }
    if(g.tl==='ordinary'||g.tl==='noise'){ return g.fa ? {t:'误报',c:'bad'} : {t:'正确判普通',c:'good'}; }
    if(g.tl==='unseen'){ return g.fa ? {t:'误判',c:'bad'} : {t:'拒识',c:'good'}; }
    return {t:'未标注',c:'neutral'};
  }
  function renderOverview(){
    if(!hasRun()) return;
    var a=aggregate(RUN.rows), m=RUN.meta||{};
    var src=[]; if(m.uploads) src.push(m.uploads+' 个上传文件'); if(m.paths) src.push(m.paths+' 个路径');
    var labeled=(a.truth_hv+a.truth_ord+a.truth_unseen)>0;
    var metaEl=document.getElementById('ovMeta');
    if(metaEl) metaEl.innerHTML='<b>本次运行</b><span>来源：'+esc(src.join(' + ')||'本次输入')+'</span><span>口径：'+profileLabel(m.profile)+'</span><span>模式：'+(m.mode==='multi'?'多信号':'单信号')+'</span><span>记录：'+a.total+' 条</span><span>用时：'+(m.elapsed!=null?m.elapsed.toFixed(1)+' s':'—')+'</span><span>完成于：'+esc(m.finishedAt||'—')+'</span>'+(RUN.errors.length?'<span class="warn-txt">警告 '+RUN.errors.length+' 条</span>':'')+(labeled?'':'<span class="warn-txt">未标注：不计算命中 / 误报率</span>')+'</div>';
    var cards=[];
    cards.push({l:'记录数',v:String(a.total),s:'本次运行'});
    cards.push({l:'判为高价值',v:String(a.hv),s:'占 '+(a.total?fmtPct(a.hv/a.total):'—')});
    if(a.truth_hv){ cards.push({l:'高价值命中',v:String(a.hit),s:'召回 '+fmtPct(a.hit/a.truth_hv)+'（'+a.hit+'/'+a.truth_hv+'）',c:'good'}); cards.push({l:'高价值漏检',v:String(a.miss),s:a.hit_wrong?('含族错 '+a.hit_wrong+' 条'):'未命中',c:a.miss?'bad':''}); }
    else { cards.push({l:'高价值命中',v:'—',s:'未提供高价值标注'}); }
    if(a.truth_ord){ cards.push({l:'普通误报',v:String(a.fa),s:'误报率 '+fmtPct(a.fa/a.truth_ord)+'（'+a.fa+'/'+a.truth_ord+'）',c:a.fa?'bad':'good'}); }
    else { cards.push({l:'普通误报',v:'—',s:'未提供普通 / 噪声标注'}); }
    if(a.truth_unseen){ cards.push({l:'未见拒识',v:String(a.rej),s:'拒识率 '+fmtPct(a.rej/a.truth_unseen)+'（'+a.rej+'/'+a.truth_unseen+'）',c:'good'}); }
    if(a.fa_unseen){ cards.push({l:'未见类误判',v:String(a.fa_unseen),s:'未见样本被判为高价值',c:'bad'}); }
    if(a.undet){ cards.push({l:'证据不足 / 待复核',v:String(a.undet),s:'需人工复核',c:'warn'}); }
    if(a.unknown){ cards.push({l:'未标注',v:String(a.unknown),s:'不计命中 / 误报'}); }
    cards.push({l:'平均置信度',v:a.conf_n?(a.conf_sum/a.conf_n).toFixed(3):'—',s:'n='+a.conf_n});
    cards.push({l:'累计耗时',v:a.el_sum.toFixed(1)+' s',s:(a.el_n?(a.el_sum/a.el_n).toFixed(2)+' s/条':'—')});
    var kbox=document.getElementById('ovKpis');
    if(kbox) kbox.innerHTML=cards.map(function(c){ return '<div class="ov-kpi '+(c.c||'')+'"><span>'+esc(c.l)+'</span><b>'+esc(c.v)+'</b><i>'+esc(c.s)+'</i></div>'; }).join('');
    renderOvSnr(a); renderOvFamily(a); renderOvReasons(a); renderOvConf(a); renderOvErrors(a, labeled);
  }
  function renderOvSnr(a){
    var box=document.getElementById('ovSnr'); if(!box) return;
    var keys=Object.keys(a.snr);
    var real=keys.filter(function(k){ return k!=='未知'; });
    if(!real.length){ box.innerHTML='<div class="run-hint">本次数据未提供 SNR（无 snr_db 字段或未能解析），仅按总体统计。</div>'; return; }
    keys.sort(function(x,y){ if(x==='未知') return 1; if(y==='未知') return -1; return Number(x)-Number(y); });
    var bars='', rows='';
    keys.forEach(function(k){
      var g=a.snr[k];
      if(g.truth_hv) bars+=barRow(snrLabel(k), g.hit/g.truth_hv, g.hit+'/'+g.truth_hv+' · '+fmtPct(g.hit/g.truth_hv), 'good');
      rows+='<tr><td>'+esc(snrLabel(k))+'</td><td class="num">'+g.n+'</td>'+(g.truth_hv?'<td class="num">'+g.hit+'/'+g.truth_hv+'</td><td class="num">'+fmtPct(g.hit/g.truth_hv)+'</td>':'<td class="num">—</td><td class="num">—</td>')+(g.truth_ord?'<td class="num">'+g.fa+'</td>':'<td class="num">—</td>')+(g.truth_unseen?'<td class="num">'+g.rej+'/'+g.truth_unseen+'</td>':'<td class="num">—</td>')+'</tr>';
    });
    box.innerHTML=(bars?'<div class="bars">'+bars+'</div>':'<div class="run-hint">本次数据没有高价值真值标注，无法计算按 SNR 的召回；下方仅显示计数。</div>')+
      '<div class="table-wrap"><table class="tbl"><thead><tr><th>SNR</th><th class="num">记录数</th><th class="num">高价值命中</th><th class="num">识别率</th><th class="num">普通误报</th><th class="num">未见拒识</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
  }
  function renderOvFamily(a){
    var box=document.getElementById('ovFamily'); if(!box) return;
    var order={high_value:0,ordinary:1,noise:1,unseen:2,unknown:3};
    var arr=Object.keys(a.fam).map(function(k){ return a.fam[k]; });
    arr.sort(function(x,y){ var o=(order[x.tl]===undefined?9:order[x.tl])-(order[y.tl]===undefined?9:order[y.tl]); if(o) return o; return y.n-x.n; });
    var rows=arr.map(function(g){
      var lab=g.t?(FAMILY_ZH[g.t]||famShort(g.t)):(g.tl==='unknown'?'未标注':tlTxt(g.tl)+'（未分族）');
      var c=famConclusion(g);
      var hitc=(g.tl==='high_value')?(g.hit+'/'+g.n):'—';
      var fac=(g.tl==='ordinary'||g.tl==='noise'||g.tl==='unseen')?String(g.fa):'—';
      var rejc=(g.tl==='unseen')?(g.rej+'/'+g.n):'—';
      return '<tr><td>'+esc(lab)+'</td><td class="num">'+g.n+'</td><td class="num">'+hitc+'</td><td class="num">'+fac+'</td><td class="num">'+rejc+'</td><td><span class="mini-tag '+c.c+'">'+esc(c.t)+'</span></td></tr>';
    }).join('');
    box.innerHTML='<div class="table-wrap"><table class="tbl"><thead><tr><th>真值族</th><th class="num">样本</th><th class="num">高价值命中</th><th class="num">误报</th><th class="num">拒识</th><th>结论</th></tr></thead><tbody>'+(rows||'<tr><td colspan="6">—</td></tr>')+'</tbody></table></div>';
  }
  function renderOvReasons(a){
    var box=document.getElementById('ovReasons'); if(!box) return;
    var arr=Object.keys(a.reason).map(function(k){ return [k,a.reason[k]]; }).sort(function(x,y){ return y[1]-x[1]; });
    var total=a.total||1;
    box.innerHTML='<div class="bars">'+arr.map(function(p){ return barRow(p[0], p[1]/total, p[1]+' 条 · '+fmtPct(p[1]/total), 'alt'); }).join('')+'</div>';
  }
  function renderOvConf(a){
    var box=document.getElementById('ovConf'); if(!box) return;
    if(!a.conf_n){ box.innerHTML='<div class="run-hint">本次结果未包含置信度字段。</div>'; return; }
    var bars='';
    for(var i=0;i<10;i++){
      var n=a.conf[i];
      bars+=barRow((i/10).toFixed(1)+' – '+((i+1)/10).toFixed(1), n/a.conf_n, n+' 条 · '+fmtPct(n/a.conf_n), i>=6?'good':(i>=3?'':'alt'));
    }
    box.innerHTML='<div class="bars">'+bars+'</div>';
  }
  function renderOvErrors(a, labeled){
    var box=document.getElementById('ovErrors'); if(!box) return;
    if(!labeled){ box.innerHTML='<div class="run-hint">未标注数据：无法判定漏检 / 误报。若数据按目录约定存放（high_value/、ordinary/、noise/、unseen_*/）或提供标注，重新运行后会在此列出漏检与误报明细。</div>'; return; }
    if(!a.errs.length){ box.innerHTML='<div class="note good">本次运行未出现漏检或误报。</div>'; return; }
    var rows=a.errs.map(function(r){
      var isMiss=(r.tl==='high_value');
      var tag=isMiss?'漏检':(r.tl==='unseen'?'未见类误判':'误报');
      var tagc=isMiss?'warn':(r.tl==='unseen'?'bad':'bad');
      var v=verdict(r);
      return '<div class="err-row"><span class="mini-tag '+tagc+'">'+tag+'</span> <code>'+esc(r.f)+'</code><div class="err-detail">真值 '+esc(truthLabel(r))+(r.snr!=null?(' · '+r.snr+' dB'):'')+' → '+esc(v.t)+'（置信度 '+(r.conf!=null?r.conf.toFixed(3):'—')+'）· 原因 <code>'+esc(r.reason)+'</code></div></div>';
    }).join('');
    box.innerHTML='<div class="err-list">'+rows+'</div>';
  }

  /* ================= 结果明细 ================= */
  var exReady=false, exPage=0, EX_PAGE=50, exView=[], exSel=null;
  function exFilter(){
    var q=(document.getElementById('exSearch').value||'').trim().toLowerCase();
    var truth=document.getElementById('exTruth').value;
    var snr=document.getElementById('exSnr').value;
    var outc=document.getElementById('exOutcome').value;
    exView=RUN.rows.filter(function(r){
      if(truth && truthKey(r)!==truth) return false;
      if(snr!=='' && String(r.snr==null?'null':r.snr)!==snr) return false;
      if(outc){
        if(outc==='hit' && !(r.tl==='high_value'&&r.hv)) return false;
        if(outc==='miss' && !(r.tl==='high_value'&&!r.hv)) return false;
        if(outc==='fa' && !((r.tl==='ordinary'||r.tl==='noise'||r.tl==='unseen')&&r.hv)) return false;
        if(outc==='ord' && !((r.tl==='ordinary'||r.tl==='noise')&&!r.hv)) return false;
        if(outc==='unseen' && !(r.tl==='unseen'&&!r.hv)) return false;
        if(outc==='unknown' && !(r.tl==='unknown'||!r.tl)) return false;
      }
      if(q){ var hay=(r.f+' '+r.t+' '+r.pred+' '+r.reason+' '+famShort(r.t)+' '+famShort(r.pred)).toLowerCase(); if(hay.indexOf(q)<0) return false; }
      return true;
    });
  }
  function exStats(){
    var a=aggregate(exView);
    var el=document.getElementById('exStats'); if(!el) return;
    el.innerHTML='<span>筛选结果 <b>'+exView.length+'</b> / '+RUN.rows.length+' 条</span>'+
      '<span>高价值命中 <b>'+a.hit+'</b> / '+a.truth_hv+'</span><span>普通误报 <b>'+a.fa+'</b> / '+a.truth_ord+'</span><span>未见拒识 <b>'+a.rej+'</b> / '+a.truth_unseen+'</span>'+((a.unknown||a.fa_unseen)?'<span>未标注 <b>'+a.unknown+'</b> · 未见误判 <b>'+a.fa_unseen+'</b></span>':'');
  }
  function exRow(r,i){
    var v=verdict(r);
    return '<tr data-i="'+i+'"'+(exSel===r?' class="sel"':'')+'><td><code style="font-size:11.5px">'+esc(r.f)+'</code></td><td>'+esc(truthLabel(r))+'</td><td class="num">'+(r.snr!=null?r.snr:'—')+'</td>'+
      '<td><span class="mini-tag '+v.c+'">'+esc(v.t)+'</span></td><td>'+esc(r.pred?famShort(r.pred):'—')+'</td><td class="num">'+(r.conf!=null?r.conf.toFixed(3):'—')+'</td>'+
      '<td><code style="font-size:11px">'+esc(r.reason)+'</code></td><td class="num">'+(r.el!=null?r.el.toFixed(2)+' s':'—')+'</td></tr>';
  }
  function renderEx(){
    if(!exReady) return;
    exFilter(); exStats();
    var pages=Math.max(1,Math.ceil(exView.length/EX_PAGE));
    if(exPage>=pages) exPage=pages-1; if(exPage<0) exPage=0;
    var start=exPage*EX_PAGE, slice=exView.slice(start,start+EX_PAGE);
    var body=document.getElementById('exBody'); if(body) body.innerHTML=slice.length?slice.map(function(r,i){ return exRow(r,start+i); }).join(''):'<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px">没有匹配的样本</td></tr>';
    var info=document.getElementById('exPageInfo'); if(info) info.textContent='第 '+(exPage+1)+' / '+pages+' 页 · 本页 '+slice.length+' 条 · 共 '+exView.length+' 条';
    var prev=document.getElementById('exPrev'), next=document.getElementById('exNext');
    if(prev) prev.disabled=exPage<=0; if(next) next.disabled=exPage>=pages-1;
  }
  function rebuildExFilters(){
    var tsel=document.getElementById('exTruth'); var ssel=document.getElementById('exSnr');
    if(!tsel||!ssel) return;
    var cur=tsel.value, scur=ssel.value;
    var keys=[], seen={}, first={};
    RUN.rows.forEach(function(r){ var k=truthKey(r); if(!seen[k]){ seen[k]=1; keys.push(k); first[k]=r; } });
    tsel.innerHTML='<option value="">真值：全部</option>'+keys.map(function(k){ var r0=first[k]; var lab=(r0&&r0.t)?(FAMILY_ZH[r0.t]||famShort(r0.t)):(k==='unknown'?'未标注':tlTxt(r0?r0.tl:'unknown')+'（未分族）'); return '<option value="'+esc(k)+'">真值：'+esc(lab)+'</option>'; }).join('');
    tsel.value=seen[cur]?cur:'';
    var vals=[], sd={};
    RUN.rows.forEach(function(r){ var k=(r.snr==null?'null':String(r.snr)); if(!sd[k]){ sd[k]=1; vals.push(k); } });
    vals.sort(function(x,y){ if(x==='null') return 1; if(y==='null') return -1; return Number(x)-Number(y); });
    ssel.innerHTML='<option value="">SNR：全部</option>'+vals.map(function(v){ return '<option value="'+v+'">SNR：'+(v==='null'?'未知':v+' dB')+'</option>'; }).join('');
    ssel.value=sd[scur]?scur:'';
  }
  function initExplorer(){
    if(exReady) return; exReady=true;
    ['exSearch','exTruth','exSnr','exOutcome'].forEach(function(id){
      var el=document.getElementById(id); if(!el) return;
      el.addEventListener('input',function(){ exPage=0; renderEx(); });
      el.addEventListener('change',function(){ exPage=0; renderEx(); });
    });
    var rs=document.getElementById('exReset');
    if(rs) rs.addEventListener('click',function(){ ['exSearch','exTruth','exSnr','exOutcome'].forEach(function(id){ var e=document.getElementById(id); if(e) e.value=''; }); exPage=0; exSel=null; var d=document.getElementById('exDetail'); if(d) d.innerHTML=''; renderEx(); });
    var prev=document.getElementById('exPrev'), next=document.getElementById('exNext');
    if(prev) prev.addEventListener('click',function(){ if(exPage>0){ exPage--; renderEx(); } });
    if(next) next.addEventListener('click',function(){ exPage++; renderEx(); });
    var eb=document.getElementById('exBody');
    if(eb) eb.addEventListener('click',function(e){
      var tr=e.target.closest('tr'); if(!tr) return;
      var i=parseInt(tr.getAttribute('data-i'),10);
      var slice=exView.slice(exPage*EX_PAGE,exPage*EX_PAGE+EX_PAGE); var r=slice[i]; if(!r) return;
      exSel=r; renderEx();
      var d=document.getElementById('exDetail'); if(d){ d.innerHTML=renderDetail(r); try{ d.scrollIntoView({behavior:'smooth',block:'nearest'}); }catch(err){} }
    });
    renderEx();
  }

  /* ================= 推理演示（仅使用本次运行结果） ================= */
  var wbReady=false, wbSel=null, wbFilter='all', wbBusy=false;
  function stepEls(){ return [].slice.call(document.querySelectorAll('#wbSteps .step')); }
  function stepText(r){
    if(isHV9(r)){
      var ok9=!(r.cbad&&r.cbad.length);
      var top9=topProbs(r,3).map(function(p){ return famShort(p[0])+' '+p[1].toFixed(4); }).join('，')||'—';
      return {
        1:'文件 '+r.f+(r.snr!=null?(' · SNR '+r.snr+' dB'):'')+' · 真值 '+(r.t?famShort(r.t):'未标注')+'（'+tlTxt(r.tl)+'）',
        2:'b95 '+fmtBw(r.b95)+' · 带宽 '+fmtBw(r.bw)+' · flatness '+fmtNum(r.flat,3)+' · snr_est '+(r.snr_est!=null? r.snr_est.toFixed(2)+' dB':'—')+' · comb_sig1 '+(r.cs1!=null? r.cs1.toFixed(2)+'σ':'—')+' · PSD 峰均差 '+(r.pex!=null? r.pex.toFixed(1)+' dB':'—'),
        3:'Top3：'+top9,
        4:'规则可行候选集 '+(r.pset||[]).length+' 类 ['+(r.pset||[]).map(famShort).join(', ')+'] · 归一化 Top1='+(r.pred?famShort(r.pred):'—')+' · 置信度 '+(r.conf!=null? r.conf.toFixed(3):'—'),
        5:'fc/fs 频段与结构校验：'+(ok9?'通过':'未通过（'+(r.cbad||[]).join('；')+'）')+' · 跳频 '+(r.hop!=null? r.hop.toFixed(1)+' Hz':'—')+' / '+fmtNum(r.hnc,1)+' 信道 · 脉冲 '+fmtNum(r.pn,1)+' 个 / '+(r.pw!=null? (r.pw*1000).toFixed(1)+' µs':'—')+' · comb '+(r.pok?'通过':'未通过'),
        6:'is_high_value='+(r.hv?'true':'false')+' · family='+(r.fam||'—')+' · confidence='+(r.conf!=null? r.conf.toFixed(3):'—')+' · reason='+r.reason+' · 耗时 '+(r.el!=null? r.el.toFixed(2)+' s':'—')
      };
    }
    var top3=topProbs(r,3).map(function(p){ return famShort(p[0])+' '+p[1].toFixed(4); }).join('，')||'—';
    var fu=r.fusion||{}; var fk=Object.keys(fu);
    var ftxt = fk.length ? fk.map(function(k){
      var f=fu[k]||{};
      var tb=(f.type_bad||[]).map(badShort).join('、');
      return famShort(k)+'：一致性 level '+(f.consistency!=null?f.consistency.toFixed(2):'—')+' × 类型校验 '+(f.type_ok?'通过':'不通过（'+tb+'）')+' → 融合系数 '+(f.factor!=null?f.factor.toFixed(3):'—');
    }).join('；') : '无高价值候选族';
    return {
      1:'文件 '+r.f+(r.snr!=null?(' · SNR '+r.snr+' dB'):'')+' · 真值 '+(r.t?famShort(r.t):'未标注')+'（'+tlTxt(r.tl)+'）',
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
  function wbCounts(){
    var c={all:RUN.rows.length,miss:0,fa:0,hit:0,unseen:0,ord:0,unknown:0};
    RUN.rows.forEach(function(r){
      var tl=r.tl||'unknown';
      if(tl==='high_value'){ if(r.hv) c.hit++; else c.miss++; }
      else if(tl==='unseen'){ if(!r.hv) c.unseen++; else c.fa++; }
      else if(tl==='ordinary'||tl==='noise'){ if(r.hv) c.fa++; else c.ord++; }
      else c.unknown++;
    });
    return c;
  }
  function renderWbChips(){
    var cbox=document.getElementById('wbChips'); if(!cbox) return;
    var c=wbCounts();
    var defs=[['all','全部 '+c.all],['hit','高价值命中 '+c.hit],['miss','漏检 '+c.miss],['fa','误报 '+c.fa],['unseen','未见拒识 '+c.unseen],['ord','普通正确 '+c.ord]];
    if(c.unknown) defs.push(['unknown','未标注 '+c.unknown]);
    var ok=defs.some(function(d){ return d[0]===wbFilter; }); if(!ok) wbFilter='all';
    cbox.innerHTML=defs.map(function(d){ return '<button type="button" class="chip'+(d[0]===wbFilter?' active':'')+'" data-f="'+d[0]+'">'+esc(d[1])+'</button>'; }).join('');
  }
  function listRows(){
    var q=(document.getElementById('wbSearch')||{}).value||''; q=q.trim().toLowerCase();
    return RUN.rows.filter(function(r){
      var tl=r.tl||'unknown';
      if(wbFilter==='miss' && !(tl==='high_value' && !r.hv)) return false;
      if(wbFilter==='fa' && !(((tl==='ordinary'||tl==='noise'||tl==='unseen') && r.hv))) return false;
      if(wbFilter==='hit' && !(tl==='high_value' && r.hv)) return false;
      if(wbFilter==='unseen' && !(tl==='unseen' && !r.hv)) return false;
      if(wbFilter==='ord' && !((tl==='ordinary'||tl==='noise') && !r.hv)) return false;
      if(wbFilter==='unknown' && tl!=='unknown') return false;
      if(q){ var hay=(r.f+' '+r.t+' '+r.pred+' '+r.reason+' '+famShort(r.t)+' '+famShort(r.pred)).toLowerCase(); if(hay.indexOf(q)<0) return false; }
      return true;
    });
  }
  function renderWBList(){
    var arr=listRows();
    var hint=document.getElementById('wbListHint'); if(hint) hint.textContent='共 '+arr.length+' 条';
    var list=document.getElementById('wbList'); if(!list) return;
    if(!arr.length){ list.innerHTML='<div class="hint" style="padding:14px">没有匹配的样本</div>'; list._rows=[]; return; }
    list.innerHTML=arr.map(function(r){
      var o=outcome(r);
      return '<button type="button" class="wb-item'+(wbSel===r?' active':'')+'" data-i="'+arr.indexOf(r)+'"><span class="wb-item-name">'+esc(r.f)+'</span><span class="wb-item-meta"><span class="mini-tag '+o.c+'">'+esc(o.s)+'</span>'+(r.snr!=null?('<span>'+r.snr+' dB</span>'):'')+'</span></button>';
    }).join('');
    list._rows=arr;
  }
  function setFile(r){
    var f=document.getElementById('wbFile'), m=document.getElementById('wbMeta');
    if(f) f.textContent=r? r.f : '—';
    if(m) m.textContent=r? ((r.snr!=null?('SNR '+r.snr+' dB · '):'')+'真值 '+(r.t?famShort(r.t):'未标注')+'（'+tlTxt(r.tl)+'）· 依据 '+r.reason):'从左侧选择一条样本';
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
    if(wbBusy) return;
    var st0=document.getElementById('wbStatus');
    if(!wbSel){ if(st0) st0.textContent='请先从左侧选择一条样本'; return; }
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
  function renderWb(){
    var cb=document.getElementById('wbChips');
    if(!RUN.rows.length){ if(cb) cb.innerHTML=''; var l=document.getElementById('wbList'); if(l){ l.innerHTML=''; l._rows=[]; } var h=document.getElementById('wbListHint'); if(h) h.textContent='共 0 条'; return; }
    renderWbChips(); renderWBList();
  }
  function initWB(){
    if(wbReady) return; wbReady=true;
    var cbox=document.getElementById('wbChips');
    if(cbox) cbox.addEventListener('click',function(e){
      var b=e.target.closest('.chip'); if(!b) return;
      wbFilter=b.getAttribute('data-f');
      [].slice.call(cbox.querySelectorAll('.chip')).forEach(function(x){ x.classList.toggle('active', x===b); });
      renderWBList();
    });
    var si=document.getElementById('wbSearch');
    if(si) si.addEventListener('input',renderWBList);
    var wl=document.getElementById('wbList');
    if(wl) wl.addEventListener('click',function(e){
      var b=e.target.closest('.wb-item'); if(!b) return;
      var arr=this._rows||[]; var r=arr[parseInt(b.getAttribute('data-i'),10)];
      if(r) selectWB(r,false);
    });
    var rb=document.getElementById('wbRun');
    if(rb) rb.addEventListener('click',runWB);
    renderWb();
  }

  /* ================= 自选数据（本机分析服务） ================= */
  var runReady=false, runUploads=[], runPicked=[];
  var runParent=null, runOnline=null, runDirState='idle', runWantDir='', runDirInfo=null, runReconnectTimer=null;
  var RUN_BASE=(location.protocol==='http:'||location.protocol==='https:')?location.origin:'http://127.0.0.1:8765';
  function apiUrl(p){ return (location.protocol==='http:'||location.protocol==='https:')?p:(RUN_BASE+p); }
  function numOrNull(el){ if(!el) return null; var v=(el.value||'').trim(); if(v==='') return null; var n=Number(v); return isFinite(n)?n:null; }
  function setReady(msg){ var e=document.getElementById('sbReady'); if(e) e.textContent=msg||'就绪'; }
  function runSetStatus(msg, cls){
    var st=document.getElementById('runStatus');
    if(st){ st.textContent=msg||'就绪'; st.className='run-status'+(cls?(' '+cls):''); }
  }
  function runAddErr(e){
    if(!e) return; if(RUN.errors.indexOf(e)<0) RUN.errors.push(e);
    var el=document.getElementById('runErrors'); if(!el) return;
    el.innerHTML=RUN.errors.map(function(x){ return '<div>⚠ '+esc(x)+'</div>'; }).join('');
  }
  function runOfflineBrowserHtml(){
    if(IS_APP) return '<div class="run-offline"><b>本机服务未响应</b><br>请关闭本窗口后重新打开桌面应用；已选择的数据不受影响。</div>';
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
    var box=document.getElementById('runSvc'), sb=document.getElementById('svcStatus'), sbs=document.getElementById('sbSvc');
    if(runOnline===null && box){ box.className='run-svc'; box.innerHTML='<span class="sb-dot"></span> 正在连接本机分析服务…'; }
    fetch(apiUrl('/api/health')).then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); }).then(function(h){
      var wasOffline=(runOnline===false);
      runOnline=true;
      if(runReconnectTimer){ clearTimeout(runReconnectTimer); runReconnectTimer=null; }
      var OPT=['detector','hv9_recal_policy','hv9_temperature'];
      var miss=Object.keys(h.artifacts||{}).filter(function(k){ return !h.artifacts[k].exists && OPT.indexOf(k)<0; });
      var optmiss=Object.keys(h.artifacts||{}).filter(function(k){ return !h.artifacts[k].exists && OPT.indexOf(k)>=0; });
      var detail=miss.length?(' · 缺失 artifact：'+esc(miss.join('、'))+(miss.indexOf('family')>=0||miss.indexOf('policy')>=0?'（请先运行训练 / 标定脚本）':'')):(' · 主路径 artifact 齐全'+(optmiss.length?'（可选未启用：'+esc(optmiss.join('、'))+'）':''));
      if(box){ box.className='run-svc on'; box.innerHTML='<span>●</span> 本机分析服务已连接 · newsig v'+esc(h.version)+detail; }
      if(sb) sb.textContent='本机服务：已连接 v'+h.version;
      if(sbs) sbs.textContent='已连接 v'+h.version;
      updateRunOfflineUI();
      if(wasOffline && runDirState==='offline'){ runDirState='loading'; runLoadDir(runWantDir); }
    }).catch(function(){
      runOnline=false;
      if(box){ box.className='run-svc off'; box.innerHTML=IS_APP ? '<span>●</span> 本机服务未响应，请关闭后重新打开桌面应用。' : '<span>●</span> 未连接本机分析服务：请运行 <code>python -m newsig serve --open</code>（或双击 <code>启动交付工作台.bat</code>）；本页每 2 秒自动重连，离线查看其它视图不受影响。'; }
      if(sb) sb.textContent='本机服务：未连接';
      if(sbs) sbs.textContent='未连接';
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
    }).join(''):'<span class="hint">未加入路径：点「📂 选择数据目录…」直接选文件夹，或展开「选择本机目录 / 文件」浏览后点「✓ 选择当前目录」/「＋整目录」/ 文件名加入。</span>';
  }
  function runPick(path, isDir){
    if(!path) return;
    if(runPicked.indexOf(path)<0) runPicked.push(path);
    renderPicked();
    runSetStatus('已加入 '+(isDir?'目录':'文件')+' · 待分析 '+runPicked.length+' 项');
  }
  function updateRunStat(){
    var el=document.getElementById('runStat'); if(!el) return;
    el.textContent=hasRun()? ('本次运行：'+RUN.rows.length+' 条 · 用时 '+(RUN.meta&&RUN.meta.elapsed!=null?RUN.meta.elapsed.toFixed(1)+' s':'—')) : '本次运行：尚未运行';
  }
  function renderRunKpis(){
    var el=document.getElementById('runKpis'); if(!el) return;
    var links=document.getElementById('runLinks');
    if(!RUN.rows.length){
      el.innerHTML='<div class="run-hint" style="grid-column:1/-1">分析完成后，这里显示本次运行的 KPI 与结果入口；点「▶ 开始分析」后才会产出结果与指标。</div>';
      if(links) links.hidden=true;
      return;
    }
    if(links) links.hidden=false;
    var a=aggregate(RUN.rows);
    var parts=[['记录数',String(a.total),''],['判为高价值',String(a.hv),'']];
    if(a.truth_hv){ parts.push(['高价值命中',String(a.hit),'good']); parts.push(['高价值漏检',String(a.miss),a.miss?'bad':'']); }
    if(a.truth_ord){ parts.push(['普通误报',String(a.fa),a.fa?'bad':'']); }
    if(a.fa_unseen){ parts.push(['未见类误判',String(a.fa_unseen),'bad']); }
    if(a.unknown){ parts.push(['未标注（不计命中/误报）',String(a.unknown),'']); }
    parts.push(['累计耗时',a.el_sum.toFixed(1)+' s','']);
    el.innerHTML=parts.map(function(p){ return '<div class="run-kpi '+p[2]+'"><b>'+esc(p[1])+'</b><span>'+esc(p[0])+'</span></div>'; }).join('');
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
        var pb=document.getElementById('runPathBox'); if(pb) pb.hidden=false;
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
      runOnline=true; runDirState='loaded'; runDirInfo=d; runParent=d.parent;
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
      runSetStatus('目录：子目录 '+d.n_dirs+' · IQ 文件 '+d.n_files+(d.truncated?'+（列表已截断）':''),'');
      updateRunOfflineUI();
    }).catch(function(e){
      runDirFail('读取目录失败：'+e+'（请确认已运行 python -m newsig serve --open）');
    });
  }
  function runClear(){
    runUploads=[]; runPicked=[]; RUN.rows=[]; RUN.errors=[]; RUN.meta=null; RUN.sel=null; RUN.page=0;
    renderUploads(); renderPicked();
    var d=document.getElementById('runDetail'); if(d) d.innerHTML='';
    runSetStatus('已清空');
    refreshResultViews(true);
    setReady('就绪');
  }
  function finishRun(t0){
    RUN.busy=false;
    var btn=document.getElementById('runRun'); if(btn) btn.disabled=false;
    var secs=((Date.now()-t0)/1000);
    if(RUN.meta){ RUN.meta.elapsed=secs; RUN.meta.finishedAt=new Date().toLocaleTimeString('zh-CN',{hour12:false}); RUN.meta.errors=RUN.errors.slice(); }
    refreshResultViews(true);
    setReady('就绪');
    runSetStatus('分析完成 · 记录 '+RUN.rows.length+' 条 · 用时 '+secs.toFixed(1)+' s'+(RUN.errors.length?(' · 失败/警告 '+RUN.errors.length+' 项'):''), RUN.errors.length?'bad':'');
    if(RUN.rows.length){ setTimeout(function(){ if(current()==='run') show('overview'); }, 400); }
  }
  function runStart(){
    if(RUN.busy) return;
    var uploads=runUploads.slice(), paths=runPicked.slice();
    if(!uploads.length && !paths.length){ runSetStatus('请先上传文件，或浏览本机目录选择文件 / 目录','bad'); return; }
    var mode=(document.getElementById('runMode')||{}).value||'single';
    var profile=(document.getElementById('runProfile')||{}).value||'civil';
    var fs=numOrNull(document.getElementById('runFs'));
    var fc=numOrNull(document.getElementById('runFc'));
    var thr=numOrNull(document.getElementById('runThr')); if(thr==null) thr=0.3;
    var maxf=parseInt((document.getElementById('runMax')||{}).value||'100',10); if(!isFinite(maxf)) maxf=100;
    var useDet=!(document.getElementById('runDetector')&&!document.getElementById('runDetector').checked);
    var truthAuto=!(document.getElementById('runTruth')&&!document.getElementById('runTruth').checked);
    RUN.busy=true; RUN.rows=[]; RUN.errors=[]; RUN.sel=null; RUN.page=0;
    RUN.meta={uploads:uploads.length,paths:paths.length,mode:mode,profile:profile,startedAt:Date.now()};
    var el=document.getElementById('runErrors'); if(el) el.innerHTML='';
    refreshResultViews(true);
    setReady('分析中…');
    var btn=document.getElementById('runRun'); if(btn) btn.disabled=true;
    var t0=Date.now();
    var jobs=[];
    uploads.forEach(function(u){
      jobs.push(function(){
        var q='/api/analyze_upload?name='+encodeURIComponent(u.name)+'&mode='+encodeURIComponent(mode)+'&profile='+encodeURIComponent(profile)+'&thr='+encodeURIComponent(String(thr))+'&use_detector='+(useDet?'1':'0');
        if(fs!=null) q+='&fs_hz='+encodeURIComponent(String(fs));
        if(fc!=null) q+='&fc_hz='+encodeURIComponent(String(fc));
        return fetch(apiUrl(q),{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:u.file})
          .then(function(r){
            return r.json().catch(function(){ return {error:'服务返回了非 JSON 响应（HTTP '+r.status+'）', name:u.name}; });
          })
          .then(function(res){ if(res && res.error && !res.name) res.name=u.name; return res; })
          .catch(function(e){ return {error:'上传请求失败（网络中断 / 服务未响应）：'+e, name:u.name, net:true}; });
      });
    });
    if(paths.length){
      jobs.push(function(){
        var body={paths:paths,mode:mode,profile:profile,thr:thr,use_detector:useDet,max_files:maxf,truth:truthAuto?'auto':'off'};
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
          if(res && res.error){
            runAddErr((res.name?res.name+'：':'')+res.error);
            if(res.net){ runOnline=null; runHealth(); }
          }
          else if(res){
            (res.rows||[]).forEach(function(r){ RUN.rows.push(r); });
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
    if(!RUN.rows.length){ runSetStatus('还没有结果可导出：请先运行分析','bad'); return; }
    var head=['文件','真值族','真值标签','SNR(dB)','系统判定','判为高价值','预测族','置信度','依据','预测集','耗时(s)'];
    var lines=[head.map(csvCell).join(',')];
    RUN.rows.forEach(function(r){
      var v=verdict(r);
      lines.push([r.f, r.t?famShort(r.t):'', tlTxt(r.tl), (r.snr!=null?r.snr:''), v.t, (r.hv?'是':'否'), (r.pred?famShort(r.pred):''), (r.conf!=null?r.conf.toFixed(4):''), (r.reason||''), (r.pset||[]).map(famShort).join(' / '), (r.el!=null?r.el.toFixed(2):'')].map(csvCell).join(','));
    });
    downloadFile('newsig_运行结果.csv','\ufeff'+lines.join('\r\n'),'text/csv;charset=utf-8');
    runSetStatus('已导出 CSV（'+RUN.rows.length+' 条）');
  }
  function runJson(){
    if(!RUN.rows.length){ runSetStatus('还没有结果可导出：请先运行分析','bad'); return; }
    var out={generated:new Date().toISOString(), source:'newsig 自选数据（本机分析服务）', n_rows:RUN.rows.length, elapsed_s:(RUN.meta&&RUN.meta.elapsed!=null?RUN.meta.elapsed:null), errors:RUN.errors.slice(), rows:RUN.rows};
    downloadFile('newsig_运行结果.json',JSON.stringify(out,null,1),'application/json;charset=utf-8');
    runSetStatus('已导出 JSON（'+RUN.rows.length+' 条）');
  }
  function initRun(){
    if(runReady) return; runReady=true;
    if(runOnline===null) runHealth();
    renderUploads(); renderPicked(); renderRunKpis();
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
    ['runCsv','runJson','ovCsv','ovJson'].forEach(function(id){
      var b=document.getElementById(id);
      if(b) b.addEventListener('click',function(){ if(id==='runCsv'||id==='ovCsv') runCsv(); else runJson(); });
    });
  }

  /* ================= 路由与初始化 ================= */
  function refreshResultViews(resetFilters){
    updateEmptyStates(); renderRunKpis(); updateRunStat();
    if(resetFilters){
      exPage=0; exSel=null; wbSel=null; wbFilter='all';
      var d=document.getElementById('exDetail'); if(d) d.innerHTML='';
      var wbRes=document.getElementById('wbResult'); if(wbRes) wbRes.innerHTML='<div class="wb-hint">从左侧选择一条样本，点击右上角「运行分析」查看完整决策链路</div>';
      var wbSt=document.getElementById('wbStatus'); if(wbSt) wbSt.textContent='就绪';
      resetSteps(); setFile(null);
      var cb=document.getElementById('wbChips'); if(cb) cb.innerHTML='';
      var wl=document.getElementById('wbList'); if(wl){ wl.innerHTML=''; wl._rows=[]; }
      var wh=document.getElementById('wbListHint'); if(wh) wh.textContent='共 0 条';
      var ws=document.getElementById('wbSearch'); if(ws) ws.value='';
    }
    renderOverview(); rebuildExFilters(); renderEx(); renderWb();
  }
  var items=[].slice.call(document.querySelectorAll('.sb-item'));
  var viewEls=[].slice.call(document.querySelectorAll('.view'));
  function show(id){
    if(!VIEWS[id]) id='run';
    viewEls.forEach(function(v){ v.classList.toggle('active', v.id===id); });
    items.forEach(function(a){ a.classList.toggle('active', a.getAttribute('data-view')===id); });
    var meta=VIEWS[id]||{t:id,d:''};
    var vt=document.getElementById('viewTitle'), cn=document.getElementById('crumbNow'), vd=document.getElementById('viewDesc');
    if(vt) vt.textContent=meta.t||id;
    if(cn) cn.textContent=meta.t||id;
    if(vd) vd.textContent=meta.d||'';
    document.title='newsig 工作台 · '+(meta.t||id);
    // 路由用 "#/视图名"：不与视图元素 id 相同，避免浏览器把 hash 当锚点滚动到该元素（会跳过页头）
    var want='#/'+id;
    if(location.hash!==want){ try{ history.replaceState(null,'',want); }catch(e){ location.hash='/'+id; } }
    window.scrollTo(0,0);
    if(id==='run') initRun();
    if(id==='wb') initWB();
    if(id==='explorer') initExplorer();
    updateEmptyStates();
    if(id==='overview') renderOverview();
    if(id==='explorer') renderEx();
    if(id==='wb') renderWb();
  }
  function current(){ var h=(location.hash||'').replace(/^#\/?/,''); return VIEWS[h]?h:'run'; }
  items.forEach(function(a){ a.addEventListener('click',function(e){ e.preventDefault(); show(a.getAttribute('data-view')); }); });
  document.addEventListener('click',function(e){
    var g=e.target.closest? e.target.closest('[data-goto]'):null;
    if(g){ e.preventDefault(); var id=g.getAttribute('data-goto'); if(VIEWS[id]) show(id); return; }
    var t=e.target.closest? e.target.closest('[data-top]'):null;
    if(t){ e.preventDefault(); window.scrollTo({top:0,behavior:'smooth'}); }
  });
  window.addEventListener('hashchange',function(){ show(current()); });
  runHealth();  // 任意落地视图都探测本机服务，保证状态栏/侧栏状态一致
  show(current());
  refreshResultViews(true);
  updateRunStat();
})();
"""
# --------------------------------------------------------------------------- #
# 页面组装
# --------------------------------------------------------------------------- #
def render() -> str:
    """渲染交付工作台（单文件 HTML）。不含任何预置评测结果：结果只来自本次运行。"""
    ver = __version__
    now = datetime.now()
    n_tests = test_count()
    meta_json = json.dumps(
        {"reason": REASON_ZH, "family": FAMILY_ZH, "short": FAMILY_SHORT,
         "hv": {"civil": list(HV_CLASSES), "hv9": list(HV9_HV_CLASSES)}},
        ensure_ascii=False, separators=(",", ":"),
    ).replace("</", "<\\/")
    bodies = {"run": RUN_BODY, "overview": OV_BODY, "explorer": EX_BODY, "wb": WB_BODY, "doc": DOC_BODY}
    views_html = "\n".join(view(vid, bodies[vid]) for vid, *_ in VIEW_SPEC)
    page = f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>newsig 工作台 · 9 族高价值信号识别</title>
<meta name="description" content="newsig 9 族高价值信号识别与筛选 · 自选数据交付工作台（v{esc(ver)}）">
<style>{CSS}{APP_CSS}{EXTRA_CSS}</style>
</head>
<body>
<div class="app">
  <header class="titlebar">
    <div class="tb-left">
      <span class="app-mark" aria-hidden="true"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h3l2-6 3 12 3-9 2 3h5"/></svg></span>
      <span class="tb-name">newsig · 新信号筛选算法</span>
      <span class="tb-sub">9 族高价值信号识别与筛选 · 自选数据交付工作台</span>
      <span class="tb-pill">v{esc(ver)}</span>
    </div>
    <div class="tb-right">
      <span class="tb-chip">数据：本次运行（本机）</span>
      <span class="tb-chip" id="chipMode">单文件 · 可离线</span>
      <button class="tb-btn" id="themeBtn" type="button">深色模式</button>
      <button class="tb-btn" type="button" onclick="window.print()">打印 / 导出 PDF</button>
    </div>
  </header>
  <aside class="sidebar">
    {_sidebar()}
    <div class="sb-foot">
      <div class="sb-kpi"><span>评测样本</span><b>不预置</b></div>
      <div class="sb-kpi"><span>单元测试</span><b>{n_tests} 项</b></div>
      <div class="sb-kpi"><span>本机服务</span><b id="sbSvc">检测中…</b></div>
      <div class="sb-kpi"><span>版本</span><b>v{esc(ver)}</b></div>
      <div class="sb-kpi"><span>结果来源</span><b>本次运行</b></div>
    </div>
  </aside>
  <div class="workarea">
    <div class="topbar">
      <div>
        <div class="tb-path"><span>newsig</span><span>/</span><b id="crumbNow">自选数据</b></div>
        <h1><span id="viewTitle">自选数据</span><span class="view-desc" id="viewDesc">上传文件或选择本机目录 · 在本机完成推理 · 结果仅来自本次运行</span></h1>
      </div>
      <div class="topbar-right">
        <button class="btn" type="button" data-goto="run">⇪ 自选数据</button>
        <button class="btn" type="button" data-goto="wb">▶ 推理演示</button>
        <button class="btn" type="button" data-top>↑ 顶部</button>
      </div>
    </div>
    <main class="content" id="content">
{views_html}
    </main>
    <div class="statusbar">
      <span><span class="sb-dot" id="sbDot"></span><span id="sbReady">就绪</span></span>
      <span id="sbNet">离线查看 · 0 外网请求</span>
      <span id="svcStatus">本机服务：检测中…</span>
      <span id="runStat">尚未运行</span>
      <span class="sp"></span>
      <span>newsig v{esc(ver)}</span>
      <span>生成于 {now.strftime("%Y-%m-%d %H:%M")}</span>
    </div>
  </div>
</div>
<script id="metaData" type="application/json">{meta_json}</script>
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
    ap = argparse.ArgumentParser(description="生成交付工作台（单文件 HTML，数据驱动）")
    ap.add_argument("--out", default=str(DOCS / "交付结果页.html"))
    a = ap.parse_args()
    out = build(a.out)
    print(f"written: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
