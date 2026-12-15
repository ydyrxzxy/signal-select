"""桌面版发布收尾：同步使用说明到 dist，并把整目录打成 zip 发布包。

用法（通常在 PyInstaller 打包之后）::

    & $py packaging\\make_release.py

也可被 ``打包桌面版.bat`` 调用；发布包路径：``dist/newsig交付工作台-v<version>-win64.zip``，
解压后得到 ``newsig交付工作台/`` 目录，双击其中的 ``newsig交付工作台.exe`` 即可运行。
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 直接运行 packaging/make_release.py 时 sys.path[0] 是 packaging/
    sys.path.insert(0, str(ROOT))
DIST_DIR = ROOT / "dist"
APP_DIR = DIST_DIR / "newsig交付工作台"
EXE_NAME = "newsig交付工作台.exe"
NOTE_SRC = ROOT / "docs" / "使用说明_桌面版.txt"
NOTE_NAME = "使用说明.txt"


def zip_name(version: str) -> str:
    """发布包文件名。"""
    return f"newsig交付工作台-v{version}-win64.zip"


def pack_release(
    app_dir: Path = APP_DIR,
    dist_dir: Path = DIST_DIR,
    version: str | None = None,
    *,
    note_src: Path | None = NOTE_SRC,
) -> Path:
    """校验程序目录 → 同步使用说明 → 打 zip；返回 zip 路径。

    只打包 ``app_dir`` 整目录（zip 内顶层目录为 ``app_dir.name/``），不修改 ``app_dir`` 内其它文件。
    若 ``app_dir`` 缺少 exe（未打包或正在被占用），抛 ``FileNotFoundError``。
    """
    app_dir = Path(app_dir)
    dist_dir = Path(dist_dir)
    exe = app_dir / EXE_NAME
    if not exe.exists():
        raise FileNotFoundError(f"未找到桌面版可执行文件：{exe}（请先运行 PyInstaller 打包）")
    if version is None:
        from newsig import __version__

        version = __version__
    if note_src is not None and Path(note_src).exists():
        shutil.copyfile(note_src, app_dir / NOTE_NAME)
    dist_dir.mkdir(parents=True, exist_ok=True)
    zpath = dist_dir / zip_name(str(version))
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(app_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(Path(app_dir.name) / p.relative_to(app_dir)))
    return zpath


def main() -> int:
    try:
        zpath = pack_release()
    except FileNotFoundError as exc:
        print(f"发布失败：{exc}", file=sys.stderr)
        return 1
    size_mb = zpath.stat().st_size / 1048576
    app = APP_DIR / EXE_NAME
    print(f"程序目录：{APP_DIR}")
    print(f"可执行文件：{app}")
    print(f"发布包：{zpath}（{size_mb:.1f} MB）")
    print(f"使用说明：{APP_DIR / NOTE_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
