"""本机分析服务测试：目录浏览、真值推断、路径展开、系统文件夹选择、HTTP 端到端、交付页「自选数据」视图（数据驱动）。

数据无关：只用 tmp_path 合成文件与噪声 IQ；CI（无 torch / 无 MenSAD 数据）可运行。
"""
from __future__ import annotations

import json
import re
import threading
import urllib.parse
import urllib.request
import http.client
from pathlib import Path

import numpy as np
import pytest

from newsig import __version__ as NEWSIG_VERSION
from newsig import serve

ROOT = Path(__file__).resolve().parents[1]


def _noise_npz(path: Path, *, n: int = 200_000, fs: float = 240e6, fc: float = 2.4e9) -> Path:
    rng = np.random.default_rng(11)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.01
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, iq)
    else:
        np.savez(path, iq=iq, fs_hz=np.array([fs]), fc_hz=np.array([fc]))
    return path


def test_infer_truth_path_conventions(tmp_path):
    cases = [
        (tmp_path / "high_value" / "a.mat", (None, "high_value", None)),
        (tmp_path / "starlink" / "high_value" / "b.mat", ("starlink", "high_value", None)),
        (tmp_path / "ordinary" / "c.npy", (None, "ordinary", None)),
        (tmp_path / "ordinary_noise" / "noise" / "d.npz", ("ordinary_noise", "noise", None)),
        (tmp_path / "unseen_ordinary_lora" / "ordinary" / "e.npy", ("unseen_ordinary_lora", "unseen", None)),
        (tmp_path / "misc" / "unknown_signal.mat", (None, "unknown", None)),
    ]
    for p, expected in cases:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        assert serve.infer_truth(p) == expected, p


def test_dir_listing_filters_and_flags(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "x.npy").write_bytes(b"x")
    (tmp_path / "y.mat").write_bytes(b"x")
    (tmp_path / "z.txt").write_bytes(b"x")
    (tmp_path / ".hidden.npy").write_bytes(b"x")
    ls = serve.dir_listing(str(tmp_path))
    assert Path(ls["path"]) == tmp_path.resolve()
    names = {e["name"]: e for e in ls["entries"]}
    assert "sub" in names and names["sub"]["dir"] is True
    assert {"x.npy", "y.mat"} <= set(names)
    assert "z.txt" not in names and ".hidden.npy" not in names
    assert ls["n_files"] == 2
    assert ls["shortcuts"], "应给出快捷入口"
    assert ls["parent"]


def test_expand_paths_and_limits(tmp_path):
    for i in range(3):
        _noise_npz(tmp_path / f"n{i}.npy")
    (tmp_path / "readme.txt").write_text("x", encoding="utf-8")
    files, errors = serve.expand_paths([str(tmp_path), str(tmp_path / "missing.mat"), str(tmp_path / "readme.txt")],
                                        max_files=2)
    assert len(files) == 2, "max_files 截断"
    assert any("超过上限" in e for e in errors)
    assert any("路径不存在" in e for e in errors)
    assert any("不支持的文件类型" in e for e in errors)


def test_analyze_paths_synth_noise(tmp_path):
    p = _noise_npz(tmp_path / "high_value" / "noise_case.npz")
    res = serve.analyze_paths([str(tmp_path)], mode="single", max_files=5)
    assert res["n_files"] == 1 and len(res["rows"]) == 1 and res["errors"] == []
    row = res["rows"][0]
    assert Path(row["f"]).name == "noise_case.npz"
    assert row["tl"] == "high_value" and row["t"] is None  # 路径约定推断
    assert isinstance(row["hv"], bool) and isinstance(row["conf"], float)
    assert row["reason"] and isinstance(row["probs"], dict) and isinstance(row["fusion"], dict)
    for k in ("f", "t", "tl", "snr", "hv", "fam", "conf", "reason", "pred", "pset", "probs",
              "b95", "snr_est", "cs", "cs1", "cs3", "kflat", "stratum", "fusion",
              "pcomb", "unk", "pmax", "smax", "el"):
        assert k in row, k
    res2 = serve.analyze_paths([str(p)], mode="single", truth="none")
    assert res2["rows"][0]["tl"] == "unknown" and res2["rows"][0]["t"] is None


def test_http_api_roundtrip(tmp_path):
    p = _noise_npz(tmp_path / "upload_case.npz")
    httpd = serve.make_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=20) as r:
            h = json.loads(r.read().decode("utf-8"))
        assert h["ok"] is True and h["version"] and "artifacts" in h and "mensad" in h

        with urllib.request.urlopen(base + "/api/ls?path=" + urllib.parse.quote(str(tmp_path)), timeout=20) as r:
            ls = json.loads(r.read().decode("utf-8"))
        assert Path(ls["path"]) == tmp_path.resolve() and ls["n_files"] == 1

        req = urllib.request.Request(
            base + "/api/analyze",
            data=json.dumps({"paths": [str(p)], "mode": "single", "fs_hz": 240e6, "fc_hz": 2.4e9,
                                      "max_files": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read().decode("utf-8"))
        assert out["n_files"] == 1 and len(out["rows"]) == 1 and out["errors"] == []
        assert out["rows"][0]["el"] >= 0.0

        # 上传端点：直接发送 .npy 字节
        raw = p.read_bytes()
        q = urllib.parse.urlencode({"name": "upload_case.npz", "mode": "single"})
        req = urllib.request.Request(base + "/api/analyze_upload?" + q, data=raw,
                                     headers={"Content-Type": "application/octet-stream"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            up = json.loads(r.read().decode("utf-8"))
        assert up["n_files"] == 1 and len(up["rows"]) == 1 and up["errors"] == []
        assert up["rows"][0]["f"] == "upload_case.npz" and up["rows"][0]["tl"] == "unknown"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_page_has_run_view(tmp_path):
    """交付页生成器包含「自选数据」视图与客户端推理逻辑（回归防线）。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert 'id="run"' in html
    assert 'data-view="run"' in html
    assert "function initRun" in html and "function runStart" in html
    assert "/api/analyze_upload" in html and "/api/analyze" in html
    # 目录选择 / 离线引导 / 自动重连（v0.2.10 回归防线）
    assert 'id="runPickDirBtn"' in html and 'id="runAddDir"' in html and 'id="runOffline"' in html
    assert 'id="runRecheck"' in html and 'id="runCopyCmd"' in html
    assert "/api/pickdir" in html
    assert "function runPickDir" in html and "function runReconnect" in html
    assert "每 2 秒自动重连" in html and "启动交付工作台.bat" in html
    assert f"v{NEWSIG_VERSION}" in html


def test_pickdir_endpoint(monkeypatch, tmp_path):
    """GET /api/pickdir：选目录 → path；取消 → cancelled；tkinter 失败 → error（页面回退内嵌浏览）。"""
    httpd = serve.make_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def _get():
        with urllib.request.urlopen(base + "/api/pickdir", timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        monkeypatch.setattr(serve, "_ask_directory", lambda initial=None: str(tmp_path))
        picked = _get()
        assert picked == {"path": str(tmp_path), "cancelled": False}

        monkeypatch.setattr(serve, "_ask_directory", lambda initial=None: "")
        assert _get() == {"path": "", "cancelled": True}

        def _boom(initial=None):
            raise RuntimeError("tkinter 不可用")

        monkeypatch.setattr(serve, "_ask_directory", _boom)
        err = _get()
        assert err["path"] == "" and "tkinter 不可用" in err["error"]
        assert "RuntimeError" in err["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_launcher_bat_and_offline_guide():
    """启动批处理存在且可定位解释器；交付页离线引导给出命令 / 批处理 / 复制 / 重连入口。"""
    bat = ROOT / "启动交付工作台.bat"
    assert bat.is_file(), "应提供 启动交付工作台.bat 一键启动脚本"
    text = bat.read_text(encoding="utf-8")
    assert "serve --open" in text and "chcp 65001" in text
    assert ".venv" in text and "MenSAD" in text and "%~dp0" in text
    assert "pause" in text

    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert "本机分析服务未连接" in html
    assert "python -m newsig serve --open" in html
    assert "启动交付工作台.bat" in html
    assert "打开实时工作台" in html
    assert "runOfflineBrowserHtml" in html
    assert "runScheduleReconnect" in html


def test_page_data_first_no_preloaded_results():
    """数据驱动回归防线（v0.2.12）：不预置任何评测结果；默认落「自选数据」；结果只来自本次运行。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    # 1) 不再有静态评测数字 / 预置报告 / 对比视图
    assert "wbData" not in html and "reports/*.json" not in html
    assert "对比 MenSAD" not in html
    assert 'data-view="compare"' not in html and 'href="#compare"' not in html and 'id="compare"' not in html
    for token in ("98.3%", "117/120", "46/103", "63/122", "开发集高价值识别率", "516 条"):
        assert token not in html, f"页面不应预置评测数字：{token}"
    # 2) 默认落地「自选数据」；侧栏把自选数据排在结果视图之前；静态评测视图全部移除
    assert "return VIEWS[h]?h:'run'" in html
    assert 'id="crumbNow">自选数据' in html
    assert html.index('data-view="run"') < html.index('data-view="overview"')
    for vid in ("dev", "java", "detector", "more", "history", "arch", "limits", "repro"):
        assert f'data-view="{vid}"' not in html, f"不应再有静态评测视图：{vid}"
    # 3) 结果视图默认空态；唯一数据源是本次运行（RUN.rows / aggregate）；跑完才自动跳到总览
    assert 'id="ovContent" hidden' in html and 'id="exContent" hidden' in html
    assert 'id="wbContent" class="wb-layout" hidden' in html
    for token in (
        'id="ovEmpty"', 'id="exEmpty"', 'id="wbEmpty"', "尚未运行分析", "function aggregate(",
        "function renderOverview(", "RUN.rows", "function updateEmptyStates", 'data-goto="run"',
        "if(current()==='run') show('overview')",
    ):
        assert token in html, f"缺少数据驱动约定：{token}"
    # 4) 推理演示不自动选样本 / 自动运行；未选样本点运行时提示先选样本
    assert "if(!wbBusy) runWB(); }, 220" not in html
    assert "请先从左侧选择一条样本" in html
    # 5) 侧栏底部不预置评测 KPI
    assert "评测样本" in html and "不预置" in html and "结果仅来自本次运行" in html
    assert "开发集高价值识别率" not in html
    assert "本机服务" in html and "检测中" in html


def test_page_doc_view_has_no_eval_numbers():
    """「算法说明」只讲方法与工程实现，不含评测数字；metaData 只含展示映射。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert 'id="doc"' in html and "处理流程（单条信号，9 族口径）" in html and "模块地图" in html
    assert "高价值口径与 9 族规格" in html
    m = re.search(r'<script id="metaData" type="application/json">(.*?)</script>', html, re.S)
    assert m is not None
    meta = json.loads(m.group(1))
    assert set(meta) == {"reason", "family", "short", "hv"}
    assert "high_value_starlink" in meta["reason"] and "starlink" in meta["family"]
    # 9 族口径：展示映射与高价值集合来自 taxonomy（单一真源）
    assert "high_value_link4a" in meta["reason"] and "high_value_spy6" in meta["reason"]
    assert "ordinary_ordinary_digital" in meta["reason"]
    assert "link4a" in meta["family"] and "spy6" in meta["family"] and "havequick" in meta["family"]
    assert len(meta["hv"]["hv9"]) == 9 and "link16" in meta["hv"]["hv9"] and "starlink" in meta["hv"]["hv9"]
    assert meta["hv"]["civil"] == ["entel_fm", "starlink"]
    for token in ("98.3%", "117/120", "46/103", "63/122", "开发集高价值识别率"):
        assert token not in html, f"算法说明 / 页面不应出现评测数字：{token}"


def test_page_hv9_profile_wiring():
    """9 族口径接入回归防线：默认 hv9、可切 hv9_proto / civil；页面按 prof 展示证据与可行集。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert 'id="runProfile"' in html and 'value="hv9" selected' in html and 'value="civil"' in html
    assert 'value="hv9_proto"' in html and "9 族·协议仿真" in html
    assert 'value="hv9_clean"' in html and "9 族·清洗数据增强" in html
    assert 'value="hv9_fusion"' in html and "9 族·融合筛选（实验版）" in html
    assert "function isHV9(r)" in html and "function profileLabel(p)" in html
    assert "isHV9(r)" in html and "profileLabel(m.profile)" in html
    assert "默认识别口径为 <b>9 族高价值</b>" in html
    assert "rules" in html and "规则可行候选集" in html and "规格校验" in html
    assert "hv9" in html and "9 族高价值" in html
    for fam in ("Link4A", "Link11", "Link16", "Link22", "Starlink", "HaveQuick", "SPY-1D", "SPY-6"):
        assert fam in html, f"页面应包含高价值族名：{fam}"
    assert "profile=code" in html or "profile=profile" in html or "profile:profile" in html
    # 旧口径仍保留（civil 分支）
    assert "共形预测集" in html and "fusionTable" in html
    # 运行 meta 透传 profile；hv9 的 unknown 语义为「未知 / 证据不足」
    assert "RUN.meta.profile" not in html or "profile:profile" in html
    assert "未知 / 证据不足" in html and "未知 / 开集拒识" in html


def test_page_app_mode_markers():
    """桌面版（?app=1）回归防线：原生窗口模式隐藏浏览器向引导、切换桌面文案。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert "IS_APP=/[?&]app=1(?:&|$)/.test(location.search)" in html
    assert "classList.add('app-mode')" in html
    assert 'id="chipMode"' in html and 'id="sbNet"' in html
    assert "桌面版 · 本机离线" in html and "本地桌面应用 · 0 外网请求" in html
    assert "body.app-mode #runOpenLive{display:none!important}" in html
    assert "body.app-mode #runOffline{display:none!important}" in html
    assert "本机服务未响应，请关闭后重新打开桌面应用" in html
    assert "请关闭本窗口后重新打开桌面应用" in html


def test_page_hash_routes_avoid_anchor_scroll():
    """hash 路由用 "#/视图名"，不与视图元素 id 相同。

    回归：曾用 "#run" 作为 hash，而视图元素 id 也是 "run"；Chromium/WebView2 会把
    hash 当锚点滚动到该元素（在窗口较矮时被夹到页面底部），导致打开后页头说明被顶栏遮住。
    """
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert "var want='#/'+id;" in html
    assert "history.replaceState(null,'',want)" in html
    assert "history.replaceState(null,'','#'+id)" not in html
    assert 'href="#/run"' in html and 'href="#/overview"' in html
    assert 'id="run"' in html and 'id="overview"' in html
    # 旧式 #run 深链仍可解析（current() 去掉可选的 "/"）
    assert "replace(/^#\\/?/,'')" in html


def test_upload_limits_named_errors_and_connection_isolation(tmp_path, monkeypatch):
    """v0.4.1 上传健壮性：超限/不支持后缀错误带文件名、关闭连接；不污染后续请求。"""
    p = _noise_npz(tmp_path / "ok.npz", n=4000)
    raw = p.read_bytes()
    cap = len(raw) + 2048
    monkeypatch.setattr(serve, "MAX_UPLOAD_BYTES", cap)
    httpd = serve.make_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1) 超限：413 + 带文件名 + Connection: close（未读 body 必须断连）
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn.request("POST", "/api/analyze_upload?name=" + urllib.parse.quote("big.mat"),
                     body=b"\x00" * (cap + 2048), headers={"Content-Type": "application/octet-stream"})
        r = conn.getresponse()
        body = json.loads(r.read().decode("utf-8"))
        assert r.status == 413 and body["name"] == "big.mat" and "文件过大" in body["error"]
        assert r.getheader("Connection") == "close"
        conn.close()

        # 2) 新连接上传正常文件不受影响（回归：曾因残留 body 污染 keep-alive 导致后续文件失败）
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn2.request("POST", "/api/analyze_upload?name=ok.npz&mode=single", body=raw,
                      headers={"Content-Type": "application/octet-stream"})
        r2 = conn2.getresponse()
        up = json.loads(r2.read().decode("utf-8"))
        assert r2.status == 200 and up["n_files"] == 1 and up["rows"][0]["f"] == "ok.npz"
        conn2.close()

        # 3) 不支持的后缀：400 + 带文件名 + Connection: close
        conn3 = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn3.request("POST", "/api/analyze_upload?name=bad.txt", body=b"hello",
                      headers={"Content-Type": "application/octet-stream"})
        r3 = conn3.getresponse()
        b3 = json.loads(r3.read().decode("utf-8"))
        assert r3.status == 400 and b3["name"] == "bad.txt" and "不支持的文件类型" in b3["error"]
        assert r3.getheader("Connection") == "close"
        conn3.close()

        # 4) 健康信息含上传上限（页面/客户端可据此提示）
        with urllib.request.urlopen(base + "/api/health", timeout=20) as rh:
            h = json.loads(rh.read().decode("utf-8"))
        assert h["max_upload_bytes"] == cap and h["max_url_bytes"] > 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_analyze_upload_file_and_mat_v73_clear_error(tmp_path):
    """v0.4.1：上传文件分析入口 + MATLAB v7.3 (HDF5) 明确报错。"""
    from newsig.io import load_iq

    p = _noise_npz(tmp_path / "one.npz")
    out = serve.analyze_upload_file(p, "one.npz", fs_hz=240e6, fc_hz=2.4e9)
    assert out["n_files"] == 1 and out["rows"][0]["f"] == "one.npz"
    assert out["errors"] == []

    v73 = tmp_path / "v73.mat"
    header = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Wed Dec 23 19:00:00 2026 HDF5 schema 1.00 ."
    v73.write_bytes(header.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02" + b"IM" + b"\x89HDF\r\n\x1a\n" + b"\x00" * 256)
    with pytest.raises(ValueError, match="v7.3"):
        load_iq(v73)


def test_page_upload_failure_messages_are_named_and_clear():
    """v0.4.1 页面回归：上传错误带文件名、网络错误不乱报服务未启动、提示单文件上限。"""
    from newsig.scripts import build_delivery_page

    html = build_delivery_page.render()
    assert "上传请求失败（网络中断 / 服务未响应）" in html
    assert "res.name?res.name+'：':''" in html
    assert "失败/警告 " in html
    assert "单文件 ≤ 1 GB" in html
    assert "服务返回了非 JSON 响应" in html
    assert serve.MAX_UPLOAD_BYTES == 1024 * 1024 * 1024
