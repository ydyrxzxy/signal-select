"""本机分析服务测试：目录浏览、真值推断、路径展开、HTTP 端到端、交付页含「自选数据」视图。

数据无关：只用 tmp_path 合成文件与噪声 IQ；CI（无 torch / 无 MenSAD 数据）可运行。
"""
from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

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
    assert "v0.2.9" in html
