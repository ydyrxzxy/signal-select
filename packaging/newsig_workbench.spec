# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：newsig 交付工作台（Windows 桌面版，onedir 目录分发）。

构建（在仓库根目录执行）：
    & D:\\MenSAD\\.venv\\Scripts\\python.exe -m PyInstaller --clean --noconfirm packaging\\newsig_workbench.spec

产物：
    dist\\newsig交付工作台\\newsig交付工作台.exe   （整目录可压缩/拷贝分发）

说明：
- 页面 docs/交付结果页.html 与主路径 artifact（hv9 标准：hv9_family.pkl / hv9_policy.json；
  hv9 协议仿真：hv9_family_proto.pkl / hv9_policy_proto.json；真实数据重标（advisory）：
  hv9_policy_recal.json / hv9_temperature.json；newsig/data/family_specs.json；
  civil：family_v1.pkl / policy_v2.json / openset_v1.npz）
  随包打入 `_internal/`，运行时由 newsig.config 的冻结分支（sys._MEIPASS）定位。
- 不打包 torch / onnx / 训练与评测数据：桌面版面向「自选数据 → 出结果」；多信号入口在
  无学习式检测器时按 pipeline 设计自动回退能量分割（detector 不可用不影响单信号主路径）。
- pywebview 的 WebView2 运行时 DLL 由 PyInstaller 的 hook-webview 自动收集；系统需已装
  Microsoft Edge WebView2 Runtime（Win10/11 通常自带）。
"""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
APP_NAME = "newsig交付工作台"
PAGE = ROOT / "docs" / "交付结果页.html"
ART = ROOT / "newsig" / "artifacts"

datas = [
    (str(PAGE), "docs"),
    (str(ART / "hv9_family.pkl"), "newsig/artifacts"),
    (str(ART / "hv9_standard.pkl.gz"), "newsig/artifacts"),
    (str(ART / "hv9_policy.json"), "newsig/artifacts"),
    (str(ART / "hv9_family_proto.pkl"), "newsig/artifacts"),
    (str(ART / "hv9_policy_proto.json"), "newsig/artifacts"),
    (str(ROOT / "newsig" / "data" / "family_specs.json"), "newsig/data"),
    (str(ART / "family_v1.pkl"), "newsig/artifacts"),
    (str(ART / "policy_v2.json"), "newsig/artifacts"),
    (str(ART / "openset_v1.npz"), "newsig/artifacts"),
]
for optional_name in ("hv9_policy_recal.json", "hv9_temperature.json", "hv9_clean.pkl", "hv9_fusion.pkl"):
    if (ART / optional_name).is_file():
        datas.append((str(ART / optional_name), "newsig/artifacts"))

hiddenimports = [
    "sklearn.ensemble._forest",
    "tkinter",
    "tkinter.filedialog",
    "tkinter.messagebox",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "webview.platforms.win32",
    "webview.platforms.mshtml",
]

excludes = [
    "torch", "torchvision", "torchaudio",
    "onnx", "onnxruntime", "onnxscript", "onnx_ir",
    "matplotlib", "pandas", "IPython", "jupyter", "notebook",
    "pytest", "tests",
]

a = Analysis(
    [str(ROOT / "packaging" / "launch_app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "packaging" / "icon.ico"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
