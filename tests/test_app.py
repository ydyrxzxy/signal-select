"""桌面版交付工作台测试：窗口地址、冻结选择框协议、打包入口与 spec 清单。

数据无关：不启动 GUI、不依赖 torch / MenSAD 数据；CI（Linux）也可运行。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

from newsig import app, serve

ROOT = Path(__file__).resolve().parents[1]


def test_app_url_uses_app_mode():
    assert app.app_url(8765) == "http://127.0.0.1:8765/?app=1"
    assert app.app_url(0) == "http://127.0.0.1:0/?app=1"


def test_pickdir_main_writes_selection(monkeypatch, tmp_path):
    """--pickdir 子进程模式：把系统选择框结果写入 out 文件（冻结窗口化 exe 无 stdout）。"""
    picked = tmp_path / "数据目录"
    picked.mkdir()
    monkeypatch.setattr(serve, "_tk_pickdir", lambda initial=None: str(picked))
    out = tmp_path / "out.txt"
    assert app.pickdir_main(str(tmp_path), str(out)) == 0
    assert out.read_text(encoding="utf-8") == str(picked)

    # 取消（返回空串）→ 写空文件
    monkeypatch.setattr(serve, "_tk_pickdir", lambda initial=None: "")
    out2 = tmp_path / "out2.txt"
    assert app.pickdir_main("", str(out2)) == 0
    assert out2.read_text(encoding="utf-8") == ""

    # 选择框异常 → 按取消处理，不抛错
    def _boom(initial=None):
        raise RuntimeError("no display")

    monkeypatch.setattr(serve, "_tk_pickdir", _boom)
    out3 = tmp_path / "out3.txt"
    assert app.pickdir_main("", str(out3)) == 0
    assert out3.read_text(encoding="utf-8") == ""


def test_frozen_ask_directory_uses_self_pickdir(monkeypatch, tmp_path):
    """冻结打包后 _ask_directory 走自身 exe 的 --pickdir 子进程，并通过临时文件回传路径。"""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        # 新版 serve 会传 [exe, "--pickdir", start, outfile]
        out_file = Path(cmd[3])
        out_file.write_text(str(chosen), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(serve.subprocess, "run", fake_run)
    got = serve._ask_directory(str(tmp_path))
    assert got == str(chosen)
    assert calls and calls[0][1:3] == ["--pickdir", str(tmp_path)]
    assert Path(calls[0][0]).name.lower().startswith(("python", "newsig")) or calls[0][0] == sys.executable


def test_frozen_mode_paths_and_shortcuts(monkeypatch, tmp_path):
    """冻结模式下 ROOT 指向 _MEIPASS（重新加载 config 验证）；快捷入口用「程序目录」。"""
    import importlib

    from newsig import config

    with monkeypatch.context() as m:
        m.setattr(sys, "frozen", True, raising=False)
        m.setattr(sys, "_MEIPASS", str(tmp_path / "_internal"), raising=False)
        cfg = importlib.reload(config)
        assert cfg.ROOT == tmp_path / "_internal"
        assert cfg.ARTIFACTS == tmp_path / "_internal" / "newsig" / "artifacts"
    importlib.reload(config)
    assert config.ROOT == ROOT

    with monkeypatch.context() as m:
        m.setattr(sys, "frozen", True, raising=False)
        labels = [s["label"] for s in serve.shortcuts()]
    assert "程序目录" in labels and "仓库根目录" not in labels


def test_desktop_packaging_entry_points():
    """打包入口 / spec / 图标存在且把页面与主路径 artifact 打进包（回归防线）。"""
    entry = ROOT / "packaging" / "launch_app.py"
    spec = ROOT / "packaging" / "newsig_workbench.spec"
    icon = ROOT / "packaging" / "icon.ico"
    assert entry.is_file() and spec.is_file() and icon.is_file() and icon.stat().st_size > 1000
    assert "from newsig.app import main" in entry.read_text(encoding="utf-8")
    text = spec.read_text(encoding="utf-8")
    for token in (
        "交付结果页.html", "family_v1.pkl", "policy_v2.json", "openset_v1.npz",
        "console=False", "icon=str(", "newsig交付工作台", "webview.platforms.edgechromium",
        "tkinter", '"torch"',
    ):
        assert token in text, f"spec 缺少：{token}"
    assert (ROOT / "packaging" / "make_icon.py").is_file()
