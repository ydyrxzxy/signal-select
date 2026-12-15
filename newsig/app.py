"""桌面版交付工作台（Windows 原生窗口，内嵌本机分析服务）。

不打开浏览器：用 pywebview（Edge WebView2）创建原生应用窗口，窗口内加载本机
``newsig serve`` 提供的交付工作台页面（``?app=1``）；目录浏览、文件夹选择框与
「自选数据 → 出结果」全部在本进程/本机完成，不访问外网。

入口：
- 源码：``python -m newsig app``（或 ``python -m newsig.app``）
- 打包：``newsig交付工作台.exe``（PyInstaller 入口为 ``packaging/launch_app.py``）

特殊参数（供内部子进程使用）：
- ``--pickdir <初始目录> <输出文件>``：弹出系统文件夹选择框并把所选目录写入输出文件；
  窗口化 exe 没有 stdout，冻结后由 :func:`newsig.serve._ask_directory` 以该模式调起子进程。
- ``--no-gui``：只启动内嵌服务（调试 / 自动化冒烟测试用），不创建窗口。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

TITLE = "newsig · 新信号筛选算法 · 交付工作台"
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 920
WINDOW_MIN_SIZE = (1120, 700)
WINDOW_BG = "#f4f6fb"
DEFAULT_HOST = "127.0.0.1"


def app_url(port: int) -> str:
    """桌面窗口加载的地址：本机服务同源 + ``app=1``（页面据此切到桌面模式）。"""
    return f"http://{DEFAULT_HOST}:{int(port)}/?app=1"


def _screen_sizes(screens=None) -> list[tuple[int, int]]:
    """取屏幕尺寸（DIP）；取不到时返回空列表。"""
    try:
        if screens is None:
            import webview

            screens = list(webview.screens)
        return [(int(s.width), int(s.height)) for s in screens if int(s.width) > 0 and int(s.height) > 0]
    except Exception:  # noqa: BLE001 - 无桌面环境/取不到屏幕时退回默认尺寸
        return []


def window_geometry(screens=None, *, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT) -> tuple[int, int, int | None, int | None]:
    """按屏幕尺寸（DIP）自适应窗口几何：返回 (宽, 高, x, y)。

    默认 1400×920；宽不超屏幕 94%、高不超 82%（给任务栏/标题栏留余量），不小于最小尺寸，并居中显示。
    取不到屏幕信息时返回 (width, height, None, None)，交由系统默认定位。
    """
    sizes = _screen_sizes(screens)
    if not sizes:
        return width, height, None, None
    sw, sh = min(sizes)
    w = max(WINDOW_MIN_SIZE[0], min(width, int(sw * 0.94)))
    h = max(WINDOW_MIN_SIZE[1], min(height, int(sh * 0.82)))
    x = max(0, (sw - w) // 2)
    y = max(0, (sh - h) // 2)
    return w, h, x, y


def window_size(screens=None, *, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT) -> tuple[int, int]:
    """按屏幕尺寸（DIP）自适应窗口大小：默认 1400×920，但不超出当前屏幕，且不小于最小尺寸。"""
    w, h, _x, _y = window_geometry(screens, width=width, height=height)
    return w, h


def _storage_path() -> str | None:
    """WebView 本地存储目录（持久化主题偏好）；不可写时返回 None。"""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    p = Path(base) / "newsig-workbench"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return str(p)


def _msgbox(title: str, text: str, *, error: bool = True) -> None:
    """不依赖窗口的兜底错误提示（Windows 原生 MessageBox）。"""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10 if error else 0x40)
    except Exception:  # noqa: BLE001 - 非 Windows / 无桌面环境时静默
        print(f"[{title}] {text}", file=sys.stderr)


def _start_server(port: int = 0, host: str = DEFAULT_HOST):
    """在当前进程内启动本机分析服务（后台线程），返回 (server, 实际端口)。"""
    from .serve import make_server

    srv = make_server(host, int(port))
    t = threading.Thread(target=srv.serve_forever, name="newsig-http", daemon=True)
    t.start()
    return srv, int(srv.server_address[1])


def _serve_only(port: int = 0, host: str = DEFAULT_HOST) -> int:
    """``--no-gui``：只起服务并阻塞（自动化冒烟测试 / 排查用）。"""
    from .serve import make_server

    srv = make_server(host, int(port))
    actual = int(srv.server_address[1])
    print(f"newsig 桌面版内嵌服务：http://{host}:{actual}/ （app 模式；Ctrl+C 退出）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def run_app(*, port: int = 0, debug: bool = False, gui: str | None = "edgechromium") -> int:
    """启动原生窗口（pywebview + Edge WebView2）；窗口关闭后停止内嵌服务。"""
    try:
        import webview
    except Exception as exc:  # noqa: BLE001 - 缺依赖时给出可执行的替代方案
        _msgbox(TITLE, "桌面界面依赖未安装（pywebview）：\n" + str(exc)
                + "\n\n可改用浏览器模式：python -m newsig serve --open")
        return 2

    srv, actual = _start_server(port)
    url = app_url(actual)
    storage = _storage_path()
    win_w, win_h, win_x, win_y = window_geometry()
    try:
        webview.create_window(
            TITLE,
            url,
            width=win_w,
            height=win_h,
            x=win_x,
            y=win_y,
            min_size=WINDOW_MIN_SIZE,
            background_color=WINDOW_BG,
            text_select=True,
            confirm_close=False,
        )
        webview.start(
            gui=gui,
            debug=debug,
            private_mode=(storage is None),
            storage_path=storage,
        )
    except Exception as exc:  # noqa: BLE001 - 窗口启动失败时给出明确提示
        _msgbox(TITLE, "桌面窗口启动失败：\n" + str(exc)
                + "\n\n请确认已安装 Microsoft Edge WebView2 Runtime；"
                + "\n或改用浏览器模式：python -m newsig serve --open")
        return 3
    finally:
        try:
            srv.shutdown()
        except Exception:  # noqa: BLE001
            pass
    return 0


def pickdir_main(initial: str = "", out: str = "") -> int:
    """``--pickdir`` 子进程模式：弹出系统文件夹选择框并把结果写入 out（取消写空串）。"""
    path = ""
    try:
        from .serve import _tk_pickdir

        path = _tk_pickdir(initial or None) or ""
    except Exception:  # noqa: BLE001 - 选择失败按取消处理，页面回退内嵌浏览
        path = ""
    if out:
        try:
            Path(out).write_text(path, encoding="utf-8")
        except OSError:
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--pickdir":
        return pickdir_main(argv[1] if len(argv) > 1 else "", argv[2] if len(argv) > 2 else "")
    ap = argparse.ArgumentParser(prog="newsig 交付工作台（桌面版）",
                                 description="原生窗口运行交付工作台（不打开浏览器）")
    ap.add_argument("--no-gui", action="store_true", help="只启动内嵌本机服务（调试/自动化用）")
    ap.add_argument("--port", type=int, default=0, help="内嵌本机服务端口（默认自动选择空闲端口）")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--debug", action="store_true", help="打开 WebView 调试（F12 开发者工具）")
    a = ap.parse_args(argv)
    if a.no_gui:
        return _serve_only(a.port, a.host)
    return run_app(port=a.port, debug=a.debug)


if __name__ == "__main__":
    raise SystemExit(main())
