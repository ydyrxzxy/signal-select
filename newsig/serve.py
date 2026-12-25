"""本机分析服务：让交付工作台可以自选数据并实时出结果。

用法::

    python -m newsig serve                 # http://127.0.0.1:8765 ，自动重建交付页
    python -m newsig serve --open          # 启动后自动打开浏览器
    python -m newsig serve --no-build      # 不重建页面，直接用现有 docs/交付结果页.html
    python -m newsig serve --port 9000

端点（仅绑定 127.0.0.1，本机使用；CORS 允许 file:// 打开的交付页调用）::

    GET  /                     交付结果页（docs/交付结果页.html）
    GET  /api/health           服务状态、版本、artifact 可用性
    GET  /api/ls?path=<dir>    浏览本机目录（目录 + 支持的 IQ 文件 + 快捷入口）
    GET  /api/pickdir?initial=<dir>  在用户桌面弹出系统文件夹选择框（tkinter），返回所选目录
    POST /api/analyze          JSON {paths:[...], fs_hz, fc_hz, mode, thr, use_detector, max_files}
    POST /api/analyze_upload   ?name=file.npy&fs_hz=...&fc_hz=...&mode=...  请求体为文件字节

设计约定：

- 分析结果行与交付页内嵌的 ``_trim_rows`` 同构（f/t/tl/snr/hv/fam/conf/reason/pred/pset/
  probs/b95/cs/cs1/cs3/kflat/stratum/fusion/pcomb/unk/pmax/smax/el），页面复用同一套渲染；
- 真值推断：优先查 MenSAD ``dataset.json`` 索引，其次按目录/文件名约定推断（high_value /
  ordinary / noise / unseen），无法判断时为 ``unknown``（页面显示「未标注」，不作命中/误报判定）；
- 所有文件只读，不修改任何数据；分析串行加锁，模型/策略只加载一次。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .config import ARTIFACTS, MENSAD_DEV, MENSAD_UNSEEN, ROOT
from .taxonomy import HV9_HV_CLASSES, HV_CLASSES

DOCS = ROOT / "docs"
PAGE = DOCS / "交付结果页.html"
SUPPORTED_EXTS = (".mat", ".npy", ".npz")
MAX_LIST = 400
MAX_FILES = 300
DEFAULT_MAX_FILES = 100
MAX_URL_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024   # 上传单文件上限（请求体分块流式落盘，不整块进内存）
UPLOAD_CHUNK_BYTES = 1024 * 1024        # 上传/落盘分块大小
KNOWN_FAMILIES = (
    "entel_fm", "starlink", "fm_broadcast", "fm_voice", "gsm", "wifi", "tone", "noise", "qpsk_wide",
    "ordinary_fm", "ordinary_digital", "ordinary_ofdm", "ordinary_tone", "ordinary_noise", "ordinary_hard",
    "unseen_ordinary_adsb", "unseen_ordinary_ble", "unseen_ordinary_lora",
    # 9 族高价值口径（hv9）新增族
    "link16", "havequick", "link22", "link11", "link4a", "spy6", "spy1d",
)
HV9_ALL_NAMES = tuple(HV9_HV_CLASSES) + ("ordinary_fm", "ordinary_digital", "ordinary_ofdm",
                                        "ordinary_tone", "ordinary_noise")


def _norm_profile(profile: str | None) -> str:
    """规范化识别口径：``civil`` / ``hv9``（9 族标准）/ ``hv9_proto``（9 族协议仿真）。"""
    p = str(profile or "").lower()
    if p in ("hv9_clean", "hv9_fusion", "hv9_standard"):
        return p
    if p == "hv9_proto":
        return "hv9_proto"
    if p == "hv9":
        return "hv9"
    return "civil"

_LOCK = threading.Lock()
_TRUTH_INDEX: dict[str, tuple[str, str, float | None]] | None = None


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _num(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _supported(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in SUPPORTED_EXTS


def _truth_index() -> dict[str, tuple[str, str, float | None]]:
    """MenSAD 数据集索引：规范路径 → (truth 族名, 真值标签, SNR)。懒加载、缓存。"""
    global _TRUTH_INDEX
    if _TRUTH_INDEX is not None:
        return _TRUTH_INDEX
    idx: dict[str, tuple[str, str, float | None]] = {}
    bases: list[Path] = [MENSAD_DEV, MENSAD_UNSEEN]
    # hv9 生成/预览数据集（仓库 data/* 与 MenSAD _work/ds_preview）
    bases += sorted(p.parent for p in (ROOT / "data").glob("*/dataset.json"))
    for anc in MENSAD_DEV.parents:  # 从数据目录逐级上溯，找到 <MenSAD>/_work/ds_preview
        cand = anc / "_work" / "ds_preview"
        if (cand / "dataset.json").exists():
            bases.append(cand)
            break
    for base in bases:
        p = base / "dataset.json"
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for rec in d.get("records") or []:
            rel = rec.get("file")
            if not rel:
                continue
            fam = rec.get("family")
            if str(fam or "").startswith("unseen_ordinary_"):
                tl = "unseen"
            else:
                tl = str(rec.get("label") or "ordinary")
                if tl == "noise" or fam == "ordinary_noise":
                    tl = "noise"
            try:
                key = str((base / rel).resolve()).lower()
            except OSError:
                continue
            idx[key] = (fam, tl, rec.get("snr_db"))
    _TRUTH_INDEX = idx
    return idx


def infer_truth(path: str | Path) -> tuple[str | None, str, float | None]:
    """推断一条 IQ 文件的 (真值族, 真值标签, SNR)；推断不出时返回 (None, 'unknown', None)。

    顺序：MenSAD dataset.json 精确索引 → 路径/文件名约定（high_value / ordinary / noise /
    unseen_ordinary_* / 高价值族目录）→ unknown。
    """
    p = Path(path)
    try:
        key = str(p.resolve()).lower()
    except OSError:
        key = str(p).lower()
    hit = _truth_index().get(key)
    if hit is not None:
        return hit
    parts = [s.lower() for s in p.parts]
    # 目录约定：普通噪声目录可能是 ordinary_noise/noise/0001.mat，不能把子目录 "noise" 当成族名
    fam = next((s for s in reversed(parts[:-1]) if s in KNOWN_FAMILIES and s != "noise"), None)
    if fam is None and "noise" in parts[:-1]:
        fam = "ordinary_noise"
    if fam is None:
        stem = p.stem.lower()
        fam = next((k for k in KNOWN_FAMILIES if k != "noise" and k in stem), None)
    if fam is not None and fam.startswith("unseen_ordinary_"):
        tl = "unseen"
    elif fam == "ordinary_noise" or "noise" in parts:
        tl = "noise"
    elif "high_value" in parts or fam in HV_CLASSES or fam in HV9_HV_CLASSES:
        tl = "high_value"
    elif fam is not None or "ordinary" in parts:
        tl = "ordinary"
    else:
        tl = "unknown"
    return fam, tl, None


def _display_name(p: Path) -> str:
    """页面展示用的文件名：MenSAD 目录下显示相对路径（与报告一致），其余显示绝对路径。"""
    for base, prefix in ((MENSAD_DEV, ""), (MENSAD_UNSEEN, "仅开集测试/")):
        try:
            return prefix + p.resolve().relative_to(base.resolve()).as_posix()
        except (ValueError, OSError):
            continue
    # 任意含 dataset.json 的数据集根目录 → "<数据集名>/相对路径"
    try:
        cur = p.resolve().parent
        for _ in range(4):
            if (cur / "dataset.json").exists():
                return cur.name + "/" + p.resolve().relative_to(cur).as_posix()
            if cur.parent == cur:
                break
            cur = cur.parent
    except OSError:
        pass
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(p)


def row_from_result(res: dict, name: str, *, truth_fam: str | None, truth_label: str,
                    snr_db: float | None, elapsed_s: float) -> dict:
    """把 pipeline 结果压成与交付页 ``_trim_rows`` 同构的行（供 renderDetail 复用）。"""
    ev = res.get("evidence") or {}
    osd = res.get("open_set") or {}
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
    probs = {k: round(float(v), 4) for k, v in (res.get("probs") or {}).items()}
    return {
        "f": name, "t": truth_fam, "tl": truth_label, "snr": snr_db,
        "hv": bool(res.get("is_high_value")), "fam": res.get("family"),
        "conf": round(float(res.get("confidence") or 0.0), 4),
        "reason": res.get("reason"), "pred": res.get("pred_class"),
        "pset": list(res.get("prediction_set") or []), "probs": probs,
        "b95": round(float(ev.get("b95_khz") or res.get("b95_khz") or 0.0), 1),
        "snr_est": round(float(ev.get("snr_est_db") or 0.0), 2),
        "cs": round(float(ev.get("comb_sig") or 0.0), 2),
        "cs1": round(float(ev.get("comb_sig1") or 0.0), 2),
        "cs3": round(float(ev.get("comb_sig_top3") or 0.0), 2),
        "kflat": round(float(ev.get("comb_kflat") or 0.0), 3),
        "stratum": ev.get("stratum") or res.get("stratum") or "",
        "fusion": fusion,
        "pcomb": round(float(ev_os.get("p_combined", osd.get("p_combined", 0.0)) or 0.0), 5),
        "unk": bool(ev_os.get("is_unknown", osd.get("is_unknown", False))),
        "pmax": round(float(ev_os.get("p_maxprob", osd.get("p_maxprob", 0.0)) or 0.0), 5),
        "smax": round(float(ev_os.get("score_maxprob", osd.get("score_maxprob", 0.0)) or 0.0), 5),
        "el": round(float(elapsed_s or 0.0), 2),
        "prof": str((res.get("meta") or {}).get("profile") or "civil"),
        "quality_flags": res.get("quality_flags", []),
        "route": res.get("route"),
        "type_score": res.get("type_score"),
        # hv9 证据（页面在 prof=hv9 时展示；civil 行保留默认值）
        "bw": round(float(ev.get("bw_band_khz") or 0.0), 1),
        "flat": round(float(ev.get("flatness") or 0.0), 3),
        "hop": round(float(ev.get("hop_rate_hz") or 0.0), 1),
        "hnc": round(float(ev.get("hop_n_chan") or 0.0), 1),
        "pn": round(float(ev.get("pulse_n") or 0.0), 1),
        "pw": round(float(ev.get("pulse_w_med_ms") or 0.0), 4),
        "pok": bool(ev.get("comb_ok", False)),
        "pex": round(float(ev.get("psd_excess_w_snr_db") or 0.0), 2),
        "cbad": list(res.get("consistency_bad") or []),
    }


# --------------------------------------------------------------------------- #
# 目录浏览 / 路径展开
# --------------------------------------------------------------------------- #
def shortcuts() -> list[dict]:
    frozen = bool(getattr(sys, "frozen", False))
    root_label = "程序目录" if frozen else "仓库根目录"
    root_path = Path(sys.executable).resolve().parent if frozen else ROOT
    cands = [
        ("9 族测试集（hv9_test）", ROOT / "data" / "hv9_test"),
        ("9 族协议测试集（hv9_test_proto）", ROOT / "data" / "hv9_test_proto"),
        ("MenSAD 开发与测试", MENSAD_DEV),
        ("MenSAD 仅开集测试", MENSAD_UNSEEN),
        ("9 族预览（ds_preview）", MENSAD_DEV.parents[2] / "_work" / "ds_preview" if len(MENSAD_DEV.parents) > 2 else None),
        (root_label, root_path),
        ("桌面", Path.home() / "Desktop"),
        ("用户目录", Path.home()),
    ]
    return [{"label": label, "path": str(p)} for label, p in cands if p is not None and p.exists()]


_TK_PICK_TITLE = "选择数据目录（IQ 文件所在目录）"


def _start_dir(initial: str | None) -> str:
    """文件夹选择框的起始目录：合法则用给定目录，否则回退到 MenSAD 开发集 / 用户目录。"""
    start = (initial or "").strip()
    try:
        ok = bool(start) and Path(start).expanduser().is_dir()
    except OSError:
        ok = False
    if not ok:
        start = str(MENSAD_DEV) if MENSAD_DEV.exists() else str(Path.home())
    return start


def _tk_pickdir(initial: str | None = None) -> str:
    """在当前进程内弹出系统文件夹选择框，返回所选目录；取消返回 ''。

    只应由独立子进程调用（本进程即 Tk 主线程）：源码模式走 ``python -c`` 子进程，
    冻结打包后由 ``newsig.app`` 的 ``--pickdir`` 分支调用。
    """
    import tkinter as tk
    from tkinter import filedialog

    start = _start_dir(initial)
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:  # noqa: BLE001 - 个别窗口管理器不支持置顶
        pass
    root.update()
    path = filedialog.askdirectory(title=_TK_PICK_TITLE, mustexist=True, initialdir=start) or ""
    try:
        root.destroy()
    except Exception:  # noqa: BLE001
        pass
    return path


def _ask_directory(initial: str | None = None) -> str:
    """在用户桌面弹出系统文件夹选择框（独立 tkinter 子进程），返回所选目录；取消返回 ''。

    HTTP 处理线程里不能直接跑 Tk 主循环（Tk 非线程安全），所以用子进程；子进程独立主线程、
    自建隐藏 root 并置顶，通过 ``PYTHONIOENCODING=utf-8`` 回传 UTF-8 路径以兼容中文目录。
    冻结打包（PyInstaller）后没有 python 解释器可用，改为再次调用自身 exe 的
    ``--pickdir <初始目录> <输出文件>`` 模式（见 :mod:`newsig.app`）。
    """
    start = _start_dir(initial)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if getattr(sys, "frozen", False):
        fd, out_file = tempfile.mkstemp(prefix="newsig-pickdir-", suffix=".txt")
        os.close(fd)
        try:
            r = subprocess.run([sys.executable, "--pickdir", start, out_file],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=300, env=env)
            text = ""
            p = Path(out_file)
            if p.exists():
                text = p.read_text(encoding="utf-8", errors="replace").strip()
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("等待选择目录超时（300 秒）") from exc
        finally:
            try:
                os.unlink(out_file)
            except OSError:
                pass
        if r.returncode != 0:
            raise RuntimeError("文件夹选择失败（--pickdir 子进程异常退出）")
        return text
    script = (
        "import sys\n"
        "try:\n"
        "    import tkinter as tk\n"
        "    from tkinter import filedialog\n"
        "except Exception as exc:\n"
        "    print('ERR:tkinter 不可用: ' + str(exc)); sys.exit(3)\n"
        "root = tk.Tk(); root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "root.update()\n"
        "kw = {'title': '选择数据目录（IQ 文件所在目录）', 'mustexist': True}\n"
        "init = (sys.argv[1] if len(sys.argv) > 1 else '').strip()\n"
        "if init:\n"
        "    kw['initialdir'] = init\n"
        "p = filedialog.askdirectory(**kw)\n"
        "print(p or '')\n"
        "try:\n"
        "    root.destroy()\n"
        "except Exception:\n"
        "    pass\n"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", script, start],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("等待选择目录超时（300 秒）") from exc
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if r.returncode != 0 or (lines and lines[0].startswith("ERR:")):
        msg = lines[-1] if lines else (r.stderr or "tkinter 不可用").strip()
        raise RuntimeError(msg.replace("ERR:", ""))
    return lines[-1] if lines else ""


def pick_directory(initial: str | None = None) -> dict:
    """打开系统文件夹选择框；返回 {'path': 路径, 'cancelled': bool} 或 {'error': ...}。"""
    try:
        path = _ask_directory(initial)
    except Exception as exc:  # noqa: BLE001 - 目录选择失败不影响其它 API；页面回退到内嵌浏览
        return {"error": f"{type(exc).__name__}: {exc}", "path": ""}
    return {"path": path or "", "cancelled": not path}


def count_supported(base: Path, *, cap: int = 2000) -> tuple[int, bool]:
    """统计目录下支持的 IQ 文件数（递归，最多数 cap 个）。返回 (数量, 是否截断)。"""
    n = 0
    for p in base.rglob("*"):
        if any(part.startswith((".", "$")) for part in p.relative_to(base).parts):
            continue
        if _supported(p):
            n += 1
            if n >= cap:
                return n, True
    return n, False


def dir_listing(path: str | None = None) -> dict:
    """列出本机目录：子目录 + 支持的 IQ 文件（隐藏系统/隐藏项），带快捷入口与递归计数。"""
    base = Path(path).expanduser() if path else (MENSAD_DEV if MENSAD_DEV.exists() else ROOT)
    try:
        base = base.resolve()
    except OSError:
        pass
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"目录不存在或不可读：{base}")
    try:
        children = list(base.iterdir())
    except OSError as exc:
        raise PermissionError(f"无法读取目录：{base}（{exc}）") from exc
    dirs, files = [], []
    for ch in children:
        if ch.name.startswith(".") or ch.name.startswith("$"):
            continue
        try:
            if ch.is_dir():
                dirs.append(ch)
            elif _supported(ch):
                files.append(ch)
        except OSError:
            continue
    dirs.sort(key=lambda p: p.name.lower())
    files.sort(key=lambda p: p.name.lower())
    entries = []
    for d in dirs[:MAX_LIST]:
        entries.append({"name": d.name, "path": str(d), "dir": True, "size": None, "ext": ""})
    for f in files[: max(0, MAX_LIST - len(entries))]:
        try:
            size = f.stat().st_size
        except OSError:
            size = None
        entries.append({"name": f.name, "path": str(f), "dir": False, "size": size, "ext": f.suffix.lower()})
    n_files, truncated = count_supported(base)
    parent = str(base.parent) if base != base.parent else None
    return {
        "path": str(base),
        "parent": parent,
        "entries": entries,
        "shortcuts": shortcuts(),
        "n_dirs": len(dirs),
        "n_files": n_files,
        "truncated": truncated or (len(dirs) + len(files)) > MAX_LIST,
    }


def expand_paths(items: list[str], *, max_files: int = DEFAULT_MAX_FILES) -> tuple[list[Path], list[str]]:
    """把用户选择的路径（文件/目录）展开成待分析文件列表（去重、截断到 max_files）。"""
    out: list[Path] = []
    errors: list[str] = []
    for raw in items or []:
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            p = Path(raw.strip()).expanduser()
        except (OSError, ValueError) as exc:
            errors.append(f"无效路径 {raw!r}：{exc}")
            continue
        if not p.exists():
            errors.append(f"路径不存在：{p}")
            continue
        if p.is_dir():
            try:
                out.extend(sorted((f for f in p.rglob("*") if _supported(f)), key=lambda f: str(f).lower()))
            except OSError as exc:
                errors.append(f"无法遍历目录 {p}：{exc}")
        elif p.suffix.lower() in SUPPORTED_EXTS:
            out.append(p)
        else:
            errors.append(f"不支持的文件类型：{p.name}（支持 .mat / .npy / .npz）")
    seen: set[str] = set()
    uniq: list[Path] = []
    for f in out:
        try:
            key = str(f.resolve()).lower()
        except OSError:
            key = str(f).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    if len(uniq) > max_files:
        errors.append(f"共 {len(uniq)} 个文件，超过上限 {max_files}，只分析前 {max_files} 个")
        uniq = uniq[:max_files]
    return uniq, errors


# --------------------------------------------------------------------------- #
# 分析
# --------------------------------------------------------------------------- #
def _rows_for_iq(iq, fs: float, fc, name: str, *, mode: str = "single", thr: float = 0.3,
                 use_detector: bool = True, truth_fam: str | None = None,
                 truth_label: str = "unknown", snr_db: float | None = None,
                 profile: str = "civil") -> tuple[list[dict], str | None]:
    from .pipeline import analyze, analyze_multi

    t0 = time.perf_counter()
    try:
        prof = _norm_profile(profile)
        if mode == "multi":
            res_list = analyze_multi(iq, float(fs), fc,
                                     detector=(None if use_detector else False), thr=float(thr),
                                     profile=prof)
        else:
            res_list = [analyze(iq, float(fs), fc, profile=prof)]
    except Exception as exc:  # noqa: BLE001 - 单文件失败不应中断整批
        return [], f"分析失败（{type(exc).__name__}: {exc}）"
    el = round(time.perf_counter() - t0, 2)
    if not res_list:
        return [], "未检测到可分析的事件（多信号模式）"
    rows = []
    for res in res_list:
        label = name
        if mode == "multi" and len(res_list) > 1:
            label = f"{name} [{float(res.get('t0', 0.0)) * 1000:.1f}–{float(res.get('t1', 0.0)) * 1000:.1f} ms]"
        rows.append(row_from_result(res, label, truth_fam=truth_fam, truth_label=truth_label,
                                    snr_db=snr_db, elapsed_s=el))
    return rows, None


def analyze_paths(paths: list[str], *, fs_hz=None, fc_hz=None, mode: str = "single",
                  thr: float = 0.3, use_detector: bool = True,
                  max_files: int = DEFAULT_MAX_FILES, truth: str = "auto",
                  profile: str = "civil") -> dict:
    """分析一组本机路径（文件或目录）。返回 {rows, errors, n_files, elapsed_s, meta}。"""
    from .io import load_iq

    mode = "multi" if str(mode).lower() == "multi" else "single"
    profile = _norm_profile(profile)
    try:
        max_files = int(max_files or DEFAULT_MAX_FILES)
    except (TypeError, ValueError):
        max_files = DEFAULT_MAX_FILES
    max_files = max(1, min(MAX_FILES, max_files))
    fs_opt, fc_opt = _num(fs_hz), _num(fc_hz)
    t_start = time.perf_counter()
    files, errors = expand_paths(list(paths or []), max_files=max_files)
    rows: list[dict] = []
    n_ok = 0
    with _LOCK:
        for f in files:
            try:
                iq, fs_f, fc_f = load_iq(f)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{_display_name(f)}: 读取失败（{type(exc).__name__}: {exc}）")
                continue
            fs = fs_opt if fs_opt and fs_opt > 0 else fs_f
            if fs is None or fs <= 0:
                errors.append(f"{_display_name(f)}: 文件内无采样率，请填写采样率 fs_hz")
                continue
            fc = fc_opt if fc_opt is not None else fc_f
            if truth == "auto":
                tfam, tl, snr = infer_truth(f)
            else:
                tfam, tl, snr = None, "unknown", None
            got, err = _rows_for_iq(iq, fs, fc, _display_name(f), mode=mode, thr=thr,
                                    use_detector=use_detector, truth_fam=tfam, truth_label=tl,
                                    snr_db=snr, profile=profile)
            if err:
                errors.append(f"{_display_name(f)}: {err}")
                continue
            n_ok += 1
            rows.extend(got)
    return {
        "rows": rows,
        "errors": errors,
        "n_files": n_ok,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "meta": {"mode": mode, "fs_hz": fs_opt, "fc_hz": fc_opt, "max_files": max_files,
                 "use_detector": bool(use_detector), "thr": float(thr), "profile": profile},
    }


def _upload_suffix(name: str) -> str:
    """校验上传文件名后缀并返回小写后缀（不支持的格式给出可读提示）。"""
    suffix = Path(str(name or "upload")).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        raise ValueError(f"不支持的文件类型：{suffix or '(无后缀)'}（支持 .mat / .npy / .npz）")
    return suffix


def analyze_upload_file(tmp: Path, name: str, *, fs_hz=None, fc_hz=None, mode: str = "single",
                        thr: float = 0.3, use_detector: bool = True, profile: str = "civil") -> dict:
    """分析已落盘的一份上传 IQ 文件（调用方负责创建/清理临时文件；不保留文件）。"""
    from .io import load_iq

    _upload_suffix(name)
    mode = "multi" if str(mode).lower() == "multi" else "single"
    profile = _norm_profile(profile)
    fs_opt, fc_opt = _num(fs_hz), _num(fc_hz)
    t_start = time.perf_counter()
    iq, fs_f, fc_f = load_iq(tmp)
    fs = fs_opt if fs_opt and fs_opt > 0 else fs_f
    if fs is None or fs <= 0:
        raise ValueError("文件内无采样率，请填写采样率 fs_hz")
    fc = fc_opt if fc_opt is not None else fc_f
    with _LOCK:
        rows, err = _rows_for_iq(iq, fs, fc, Path(name).name, mode=mode, thr=thr,
                                 use_detector=use_detector, truth_fam=None, truth_label="unknown",
                                 snr_db=None, profile=profile)
    return {
        "rows": rows,
        "errors": [err] if err else [],
        "n_files": 0 if err else 1,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "meta": {"mode": mode, "fs_hz": fs, "fc_hz": fc, "use_detector": bool(use_detector),
                 "thr": float(thr), "profile": profile},
    }


def analyze_upload(data: bytes, name: str, *, fs_hz=None, fc_hz=None, mode: str = "single",
                   thr: float = 0.3, use_detector: bool = True, profile: str = "civil") -> dict:
    """分析浏览器上传的一份文件字节（写入临时文件后复用 io/pipeline；不保留文件）。"""
    suffix = _upload_suffix(name)
    with tempfile.TemporaryDirectory(prefix="newsig_upload_") as td:
        tmp = Path(td) / f"upload{suffix}"
        tmp.write_bytes(data)
        return analyze_upload_file(tmp, name, fs_hz=fs_hz, fc_hz=fc_hz, mode=mode, thr=thr,
                                   use_detector=use_detector, profile=profile)


def health() -> dict:
    """服务健康信息：版本、artifact、MenSAD 数据位置。"""
    arts = {
        "family": ARTIFACTS / "family_v1.pkl",
        "policy": ARTIFACTS / "policy_v2.json",
        "openset": ARTIFACTS / "openset_v1.npz",
        "detector": ARTIFACTS / "detector_v1.pt",
        "hv9_family": ARTIFACTS / "hv9_family.pkl",
        "hv9_policy": ARTIFACTS / "hv9_policy.json",
        "hv9_family_proto": ARTIFACTS / "hv9_family_proto.pkl",
        "hv9_policy_proto": ARTIFACTS / "hv9_policy_proto.json",
        "hv9_recal_policy": ARTIFACTS / "hv9_policy_recal.json",
    }
    return {
        "ok": True,
        "name": "newsig",
        "version": __version__,
        "page": str(PAGE),
        "page_exists": PAGE.exists(),
        "artifacts": {k: {"path": str(p), "exists": p.exists()} for k, p in arts.items()},
        "mensad": {"dev": {"path": str(MENSAD_DEV), "exists": MENSAD_DEV.exists()},
                   "unseen": {"path": str(MENSAD_UNSEEN), "exists": MENSAD_UNSEEN.exists()}},
        "supported_exts": list(SUPPORTED_EXTS),
        "max_files": MAX_FILES,
        "default_max_files": DEFAULT_MAX_FILES,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_url_bytes": MAX_URL_BYTES,
    }


# --------------------------------------------------------------------------- #
# HTTP 服务
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    """本机回环 HTTP 处理器：静态交付页 + JSON API。"""

    server_version = f"newsig-serve/{__version__}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静默访问日志（避免刷屏）
        return

    # ---- 响应工具 ----
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")

    def _send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            # 未消费完请求体（或已决定断连）时必须显式关闭，避免污染 HTTP/1.1 keep-alive
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _read_body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            return b""
        if n > MAX_URL_BYTES:
            self.close_connection = True   # 未读 body，必须关闭连接，否则残留字节会污染后续请求
            raise ValueError(f"请求体过大（{n} 字节 > {MAX_URL_BYTES}）")
        return self.rfile.read(n)

    def _read_upload_to_temp(self, suffix: str) -> Path:
        """把上传请求体分块流式写入临时目录（不整块进内存）；返回临时文件路径（其父目录为临时目录）。"""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            raise ValueError("请求体为空（需要上传文件字节）")
        if n > MAX_UPLOAD_BYTES:
            raise ValueError(f"文件过大（{n / (1024 * 1024):.1f} MB > 上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")
        td = Path(tempfile.mkdtemp(prefix="newsig_upload_"))
        target = td / f"upload{suffix}"
        got = 0
        try:
            with target.open("wb") as fh:
                while got < n:
                    chunk = self.rfile.read(min(UPLOAD_CHUNK_BYTES, n - got))
                    if not chunk:
                        raise ValueError(f"上传中断：已收到 {got} / {n} 字节")
                    fh.write(chunk)
                    got += len(chunk)
        except BaseException:
            shutil.rmtree(td, ignore_errors=True)
            raise
        return target

    # ---- 路由 ----
    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                if not PAGE.exists():
                    self._json({"error": f"交付页不存在：{PAGE}；请先运行 python -m newsig.scripts.build_delivery_page"}, 503)
                    return
                self._send_bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/health":
                self._json(health())
            elif u.path == "/api/ls":
                q = parse_qs(u.query)
                self._json(dir_listing((q.get("path") or [None])[0]))
            elif u.path == "/api/pickdir":
                q = parse_qs(u.query)
                self._json(pick_directory((q.get("initial") or [None])[0]))
            elif u.path == "/favicon.ico":
                self._send_bytes(b"", "image/x-icon", 204)
            else:
                self._json({"error": f"未知路径：{u.path}"}, 404)
        except FileNotFoundError as exc:
            self._json({"error": str(exc)}, 404)
        except PermissionError as exc:
            self._json({"error": str(exc)}, 403)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)}, 500)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/analyze":
                raw = self._read_body()
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._json({"error": f"请求体不是合法 JSON：{exc}"}, 400)
                    return
                if not isinstance(body, dict):
                    self._json({"error": "请求体应为 JSON 对象"}, 400)
                    return
                res = analyze_paths(
                    body.get("paths") or [],
                    fs_hz=body.get("fs_hz"), fc_hz=body.get("fc_hz"),
                    mode=body.get("mode", "single"), thr=body.get("thr", 0.3),
                    use_detector=bool(body.get("use_detector", True)),
                    max_files=body.get("max_files", DEFAULT_MAX_FILES),
                    truth=str(body.get("truth", "auto")),
                    profile=str(body.get("profile", "civil")),
                )
                self._json(res)
            elif u.path == "/api/analyze_upload":
                name = unquote((q.get("name") or ["upload.mat"])[0])
                fname = Path(name).name or "upload.mat"
                suffix = Path(fname).suffix.lower()
                if suffix not in SUPPORTED_EXTS:
                    # 不消费请求体就拒绝时必须关闭连接；错误里带文件名，页面可直接定位
                    self.close_connection = True
                    self._json({"error": f"不支持的文件类型：{suffix or '(无后缀)'}（支持 .mat / .npy / .npz）",
                                "name": fname}, 400)
                    return
                try:
                    tmp = self._read_upload_to_temp(suffix)
                except ValueError as exc:
                    # 超限 / 空 / 中断：请求体可能未读完，关闭连接后再回错误
                    self.close_connection = True
                    status = 413 if "过大" in str(exc) else 400
                    self._json({"error": str(exc), "name": fname}, status)
                    return
                try:
                    res = analyze_upload_file(
                        tmp, name,
                        fs_hz=(q.get("fs_hz") or [None])[0], fc_hz=(q.get("fc_hz") or [None])[0],
                        mode=(q.get("mode") or ["single"])[0], thr=_num((q.get("thr") or ["0.3"])[0]) or 0.3,
                        use_detector=(q.get("use_detector") or ["1"])[0] not in ("0", "false", "False"),
                        profile=(q.get("profile") or ["civil"])[0],
                    )
                except ValueError as exc:
                    self._json({"error": str(exc), "name": fname}, 400)
                    return
                finally:
                    shutil.rmtree(tmp.parent, ignore_errors=True)
                res["name"] = fname
                self._json(res)
            else:
                self._json({"error": f"未知路径：{u.path}"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)}, 500)


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """创建本机分析服务（未启动；测试可传 port=0 用随机端口）。"""
    httpd = ThreadingHTTPServer((host, int(port)), Handler)
    httpd.daemon_threads = True
    return httpd


def serve(host: str = "127.0.0.1", port: int = 8765, *, open_browser: bool = False,
          build: bool = True) -> None:
    """启动本机分析服务（阻塞直到 Ctrl+C）。"""
    import webbrowser

    if build:
        from .scripts.build_delivery_page import build as build_page

        out = build_page()
        print(f"交付页已重建：{out}")
    elif not PAGE.exists():
        raise SystemExit(f"交付页不存在：{PAGE}；请先运行 python -m newsig.scripts.build_delivery_page")
    httpd = make_server(host, port)
    actual_host, actual_port = httpd.server_address[0], httpd.server_address[1]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"newsig 本机分析服务：{url}")
    print("  · 交付工作台 → 左侧「自选数据」：上传文件 / 浏览本机目录 → 实时推理 → 导出 CSV/JSON")
    print("  · 也可直接双击项目目录的「启动交付工作台.bat」启动（自动打开浏览器）")
    print("  · API：/api/health  /api/ls  /api/pickdir  /api/analyze  /api/analyze_upload")
    print("  · Ctrl+C 停止")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="newsig 本机分析服务（自选数据推理）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    ap.add_argument("--no-build", action="store_true", help="不重建交付页")
    a = ap.parse_args(argv)
    try:
        serve(a.host, a.port, open_browser=a.open, build=not a.no_build)
    except OSError as exc:
        print(f"启动失败：{exc}\n提示：端口 {a.port} 可能被占用，可换一个端口：python -m newsig serve --port {a.port + 1}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
