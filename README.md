# 新信号筛选算法（newsig v0.6.0）

**标准筛选专项（SNR ≥ 5 dB）**：在工作台选择「9 族·标准筛选」，或运行
`python -m newsig detect 文件.mat --profile hv9_standard`。该模式专用于九族高价值与普通信号二分类，
适用于有采样率、中心频率的单信号 IQ。保留原默认模式。详见[算法、复现与仿真对照](reports/standard_screening.md)。

> 代码仓库：<https://github.com/ydyrxzxy/signal-select>（`main` 分支，后续开发与发布均在此仓库维护；克隆后见下方「快速开始」）。

按 `D:\MenSAD\docs\设计方案_v3.1_开集识别.md`（v3.1）落地的一套**独立、可运行**的开集高价值信号识别实现。
不修改 MenSAD 与信号清洗项目任何代码，只只读使用它们的评测数据。

**v0.3.0 口径升级——9 族高价值信号**（v0.3.1 判定/数据升级；**v0.4.0 协议仿真 + 真实数据复评与重标**；**v0.4.1 上传健壮性 + CI/仓库可复现**；**v0.5.0 九族融合筛选实验版 `hv9_fusion` + 现场样本标注 + 需求差距分析**；**v0.6.0 第四轮 IQ 清洗仿真外部评测（跨生成器零样本 + 域自适应）**）：按 `D:\MenSAD\docs\数据生成要求\`（`family_specs.json`）与 9 族高价值口径，
新增独立 `hv9` 识别路径（**88 维**特征 + 14 类 GBDT + 规格/结构校验 + 阈值标定），高价值族为：
**Link4A / Link11 / Link16 / Link22 / Starlink / HaveQuick 电台 / Entel DX544 25 kHz FM / SPY-1D / SPY-6**
（普通类：ordinary_fm / ordinary_digital / ordinary_noise / ordinary_tone / ordinary_ofdm）。
**ds_preview（9 族预览集 96 条）**：高价值命中 **72/72 = 100%**、普通误收 **0/24 = 0%**、型号正确率 **97.2%**（可分辨口径 **100%**）；
**独立测试集（512 条，标准口径 `hv9`）**：高价值命中 **352/352 = 100%**（Pd@−15 dB 88/88），误收 **0/160**、型号正确率 **93.8%**（可分辨口径 **99.4%**）；
**验证集（512 条）**：351/352 = 99.7%、误收 0、型号 93.7%（可分辨口径 98.8%）（验收线：Pd@0/−5 ≥95%、Pd@−10/−15 ≥80%、
普通误收 ≤1%、型号正确率 ≥90%、无法判定 ≤5%，全部 PASS；报告 `reports/hv9_{val,test,preview}.md`）。
**v0.4.0 协议仿真口径 `hv9_proto`**（数据生成器加 `--protocol-mod`：Link4A=2FSK(h=1)、Link22=QPSK、Link11/普通数字=BPSK；用于验证高带 Link4A/Link22 可区分性与特征回归，**不是真实协议实现**）：
协议测试集 512 条 **352/352 = 100%**、误收 **0/160**、型号 **99.4%**、可分辨 **99.4%**（Link22 族精确 93.8%）；协议验证集 512 条 **351/352 = 99.7%**、误收 **0/160**、型号 **99.15%**；协议预览集 64 条（非窄带子集）**48/48 = 100%**、误收 **0/16**、型号 **100%**（报告 `reports/hv9_proto_*`；协议仿真数据用 `--protocol-mod` 生成为 `data/hv9_*_proto`）。

**真实数据复评与重标（v0.4.0）**：新增 SigMF 读取与四个工具——`newsig/hv9/sigmf.py`、`scripts/eval_hv9_external.py`（带标签外部复评，validation/test/development 角色护栏）、`scripts/eval_real.py`（无标签录制 20 ms 切片疑似高价值比例筛查）、`scripts/calibrate_hv9.py`（温度+阈值重标；`--apply` 只写 advisory sidecar `hv9_policy_recal.json` / `hv9_temperature.json`，不覆盖线上策略；`--role test` 拒绝调参）；详见 [docs/真实数据复评与重标.md](docs/真实数据复评与重标.md)。演示运行见该文档 §4（ds_preview 外部复评 5/5 PASS；重标 T=1.35；普通噪声 0/32 PASS；Java-Starlink 1.333 ms 仿真块 41/41 FAIL——非真实录制，仅边界样例）。**真实录制数据本机尚不存在**，真实数据到位后按该文档 §5 Runbook 执行，并以真实数据结论为准。

**v0.4.1 上传健壮性**：单文件上传上限由 64 MiB 提升到 **1 GiB** 且**分块流式落盘**（不再整块读入内存）；超限返回 HTTP 413、不支持格式返回 400，错误 JSON 带文件名并回 `Connection: close`，修复「上一个文件过大后同一连接上的下一个文件 `Failed to fetch`」的 keep-alive 连带失败；页面上传失败显示 `文件名：原因`、区分网络错误与业务错误、汇总 `失败/警告 N 项`，`.mat v7.3`（HDF5）给出明确转换提示；单文件 > 1 GB 请用「选择本机目录 / 文件」由服务端直读。**CI 与仓库可复现**：`.gitignore` 放行 4 个核心口径产物入库（`family_v1.pkl` 2.95 MB、`openset_v1.npz` 0.13 MB、`hv9_family.pkl` 4.61 MB、`hv9_family_proto.pkl` 3.83 MB），GitHub Actions（Python 3.11 / 3.12）全量测试全绿；其余大产物（`hv9_clean.pkl`、检测器/双路数据、特征缓存、`/data/`）仍不入库、按 README 重建。

**v0.5.0 九族融合筛选实验版 `hv9_fusion`**：在 `hv9_clean` 基础上加两路 HistGradientBoosting（完整输入 88 维 / 缺中心频率 84 维）与二次筛选（完整输入高价值需 `hv9` 判定与融合分数 `≥ 0.60` 同时通过，缺频门槛 `0.72`，校验 `fc` 前分数）；新增**现场样本标注模板** `docs/field_samples.csv`（`verified=1` 才参与，按用途 / 电离层 / 对流层分组加权，禁止把用途直作特征）与**需求差距分析** `docs/screening_gap_analysis.md`（对照需求规格书 / 指南：BZGJZSX-1..3、FBZGJZSX、P-ZHZL-QXYSX-1..7；明确当前为监督式九族分类对照，非 MemSAD/ObsNet 路线）。回归（`reports/fusion_results.md`，clean → fusion）：九族完整 命中 352→352/352、定型 330→330、误收 0→0/160；九族缺频命中 324→**327**/352、误收 12→**10**/160、定型 296→**300**、待复核 16→**11**；民用完整 20→20/20（误收 3→3/52、复核 12→9）；Java 短片 68→68；未见普通完整误收 4→4/96、缺频待复核 17→39。**缺频普通误收 6.25%（10/160）仍高于 1% 目标，未过自动发布验收**；默认口径仍 `hv9`，`hv9_fusion` 为 opt-in 实验版；`hv9_fusion.pkl`（约 44 MB）本地训练、不入库。

旧民用口径（2 族高价值：entel_fm / starlink）在 9 族数据上命中为 0/72，故页面的「识别口径」默认切为 9 族（含协议仿真选项），旧口径保留可切（用于 MenSAD 民用开发集）。**全量 110 条 pytest 通过**（本地 110 passed；CI 无 torch 时 `tests/test_neural.py` 4 条自动跳过、无 `hv9_clean.pkl` 时 `tests/test_cleaning.py` 自动跳过、无 `hv9_fusion.pkl` 时 `tests/test_fusion.py` 1 条自动跳过）。

**交付结果页**：[docs/交付结果页.html](docs/交付结果页.html)（单文件离线、软件式工作台：左侧导航 + 顶栏 + 状态栏，**数据驱动 5 视图**——**自选数据（默认落地页）** / **结果总览** / **结果明细** / **推理演示** / **算法说明**；支持深浅主题、hash 深链 `#/run` `#/overview` `#/explorer` `#/wb` `#/doc`（旧式 `#run` 等仍兼容）、打印导出全部视图；重新生成：`& $py -m newsig.scripts.build_delivery_page`）。
**唯一数据源是本次运行**：页面不预置任何评测数字、报告或静态结果。打开后默认进入「自选数据」空态；只有上传或选择数据并点「▶ 开始分析」后，结果总览（命中 / 漏检 / 误报 / 拒识、按 SNR / 真值族 / 原因 / 置信度分布、漏检误报明细）、结果明细（逐条筛选、搜索、分页、完整判定 / 证据 / 概率 / 融合表、CSV / JSON 导出）与推理演示（从本次结果选样本、6 步流水线、手动运行）才会基于本次运行填充；未运行前均为空态。分析完成后会自动跳到「结果总览」。**算法说明**只讲方法、设计原则、模块地图与使用边界，不含评测数字。原「对比 MenSAD」视图及所有预置评测视图已删除（仅保留数据来源说明）。
「自选数据」需要在本机启动分析服务：**双击项目根目录 `启动交付工作台.bat`**（自动启动服务并打开 `http://127.0.0.1:8765/`），或执行 `& $py -m newsig serve --open`（见快速开始第 9 步）；也可先直接 `file://` 打开页面，再启动服务（页面每 2 秒自动重连）。未启动服务时「自选数据」显示离线引导面板（一键复制命令、重新检测服务、打开实时工作台），服务就绪后可直接点「📂 选择数据目录…」弹出系统文件夹选择框。

**桌面版（免浏览器，像下载的软件一样点击运行）**：双击项目根目录 `启动桌面版.bat`，或直接运行 `dist\newsig交付工作台\newsig交付工作台.exe`（Windows 原生窗口，内嵌本机分析服务；双击即用，不打开浏览器；图标/任务栏/桌面快捷方式均可用）。发布包：`dist\newsig交付工作台-v0.6.0-win64.zip`（解压到任意目录后双击其中的 exe）。注意：**不要运行 `build\` 目录里的 exe**——那是 PyInstaller 的中间产物，缺少 `_internal` 会报「Failed to load Python DLL ... python312.dll」；现在打包改用系统临时目录作 workpath，项目里不再生成 `build\`（旧的可直接删除）。源码运行 `& $py -m newsig app`；重新打包双击 `打包桌面版.bat`（等价于 `& $py -m PyInstaller --clean --noconfirm --workpath "%TEMP%\newsig_build" packaging\newsig_workbench.spec` 后执行 `& $py packaging\make_release.py`，见快速开始第 10 步）。桌面版与浏览器版共用同一份数据驱动工作台：打开默认「自选数据」空态，选/传数据 → 「开始分析」→ 结果总览 / 结果明细 / 推理演示。桌面版仅打包页面与主路径 artifact（9 族：`hv9_family.pkl` / `hv9_policy.json`；协议仿真：`hv9_family_proto.pkl` / `hv9_policy_proto.json`；真实数据重标 sidecar：`hv9_policy_recal.json` / `hv9_temperature.json`（存在时）；实验版 `hv9_clean.pkl` / `hv9_fusion.pkl`（存在时，未训练则省略）；`newsig/data/family_specs.json`；民用：`family_v1.pkl` / `policy_v2.json` / `openset_v1.npz`），不带 torch 与评测数据；多信号入口在无学习式检测器时按设计自动回退能量分割。

## 快速开始

```powershell
$py = 'D:\MenSAD\.venv\Scripts\python.exe'   # Python 3.12 + numpy/scipy/scikit-learn（可选 torch）
cd 'D:\新信号筛选算法'

# 0) 统一 CLI（检测/多信号/基准/评测/训练/版本）
& $py -m newsig version
& $py -m newsig detect 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试\entel_fm\high_value\0001.mat'
& $py -m newsig multi  <某IQ文件> --thr 0.3            # 默认学习式检测器；加 --no-detector 用能量分割
& $py -m newsig bench  --n 4 --snr -5
& $py -m newsig aci --state newsig\artifacts\aci_state.json --report reports\dev_v2.json
& $py -m newsig detect <文件> --aci-state newsig\artifacts\aci_state.json --truth entel_fm

# 1) 生成合成训练集（3560 条，9 类已知 + 3 类未见，4 档 SNR）
& $py -m newsig.data.build --out newsig\artifacts\train_v3.npz --workers 12

# 2) 训练族模型 + 分层共形校准 + 开集打分器 + 策略 v2（约 10 s）
& $py -m newsig.scripts.train --data newsig\artifacts\train_v3.npz --t-unknown 0.5 --q-floor 0.01

# 3) 在 MenSAD 民用物理层开发集 + 仅开集测试集上评测（516 条，约 55 s）
& $py -m newsig.scripts.eval_mensad `
  --dev-dir 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试' `
  --unseen-dir 'D:\MenSAD\_data\civil\MenSAD\数据\仅开集测试' `
  --out 'D:\新信号筛选算法\reports\eval_dev' --workers 12

# 4) 单文件推理（脚本入口）
& $py -m newsig.scripts.analyze_one 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试\entel_fm\high_value\0001.mat'

# 5) ONNX 导出（onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0，含 torch 数值对齐）
& $py -m newsig.scripts.export_onnx --out newsig\artifacts\dualpath_v1.onnx

# 6) 外部验证集一次性评测（Java-Starlink validation 103 块，1.333 ms 短块）
& $py -m newsig.scripts.eval_external `
  --csv 'D:\信号清洗\用于筛选\Java-Starlink\validation.csv' `
  --roots 'D:\MenSAD\_data\real\validation-01' 'D:\MenSAD\_data\real\validation-02' 'D:\MenSAD\_data\real\validation-03' `
  --out reports/java_validation_v021 --role validation --fc-hz 11.7e9 --workers 12

# 7) 合成开集新种子评测（384 条，约 147 s）与外部验证集评测见上
& $py -m newsig.scripts.eval_synthetic --out reports/synthetic_eval --n-per 8 --seed 20261215 --workers 12

# 8) 单元测试（110 条，含在线 ACI、对抗/鲁棒性、9 族口径、协议仿真、真实数据工具、清洗数据增强、九族融合筛选实验版、验收核对、标准筛选、第四轮 IQ 外部评测、本机分析服务与桌面版）
& $py -m pytest tests -q

# 9) 交付工作台 · 自选数据（本机分析服务：127.0.0.1:8765，自动重建页面并打开浏览器；
#    打开后默认进入「自选数据」空态，先选/传数据并点「开始分析」才有结果）
#    也可以直接双击项目根目录的 启动交付工作台.bat（等价于下面的命令）
& $py -m newsig serve --open
#    之后在左侧「自选数据」：上传 .mat/.npy/.npz；或点「📂 选择数据目录…」弹出系统文件夹选择框
#    （选中目录自动加入待分析并打开浏览列表）；或浏览本机目录（点击目录进入、点击文件加入、
#    绿色「✓ 选择当前目录（N 文件）」整目录加入，最多 300 个）→ 运行分析 → 查看判定/证据详情 → 导出 CSV/JSON

# 10) 桌面版交付工作台（原生窗口，不打开浏览器；等同双击 启动桌面版.bat / dist 下的 exe）
& $py -m newsig app
#    重新打包（可双击根目录 打包桌面版.bat；PyInstaller onedir，约 1–2 分钟；中间文件放系统临时目录，
#    不在项目内生成 build\；产物 dist\newsig交付工作台\newsig交付工作台.exe + 发布 zip）：
& $py -m PyInstaller --clean --noconfirm --workpath "$env:TEMP\newsig_build" packaging\newsig_workbench.spec
& $py packaging\make_release.py     # 同步 docs\使用说明_桌面版.txt → dist，并打 zip 发布包
#    图标重绘（可选，需要 Pillow）：& $py packaging\make_icon.py

# 11) 9 族高价值口径（v0.3.1）：数据生成 → 特征 → 训练+标定 → 评测（报告写入 reports\hv9_*.md）
#     规格来自 newsig\data\family_specs.json（9 高价值族 + 5 普通类；20 ms；SNR −15/−10/−5/0 dB）
& $py -m newsig.data.gen_hv9 --out data\hv9_train --per-snr 40 --seed 1001   # 2240 条（v0.3.1 扩增；旧 20/1120）
& $py -m newsig.data.gen_hv9 --out data\hv9_val   --per-snr 8  --seed 2002
& $py -m newsig.data.gen_hv9 --out data\hv9_test  --per-snr 8  --seed 3003
#     fs 封顶样本（starlink / spy6，fs=100 MHz；普通数据默认 fs 更高）：
& $py -m newsig.data.gen_hv9 --out data\hv9_train_cap --families starlink spy6 --per-snr 12 --seed 4004 --fs-cap 100e6
& $py -m newsig.data.gen_hv9 --out data\hv9_val_cap   --families starlink spy6 --per-snr 8  --seed 5005 --fs-cap 100e6
& $py -m newsig.data.gen_hv9 --out data\hv9_test_cap  --families starlink spy6 --per-snr 8  --seed 6006 --fs-cap 100e6
& $py -m newsig.scripts.build_hv9_features --workers 12 `
    --dataset data\hv9_train --dataset data\hv9_val --dataset data\hv9_test `
    --dataset data\hv9_train_cap --dataset data\hv9_val_cap --dataset data\hv9_test_cap `
    --dataset 'D:\MenSAD\_work\ds_preview'
& $py -m newsig.scripts.train_hv9                  # 训练 + 验证集阈值 t_hv 标定 → hv9_family.pkl / hv9_policy.json
#    单条/多信号命令行识别（9 族）：加 --profile hv9；不指定时仍为旧民用口径（兼容 MenSAD 民用开发集）
& $py -m newsig detect 'D:\MenSAD\_work\ds_preview\link16\high_value\0000.mat' --profile hv9

# 12) 真实数据复评与阈值重标（v0.4.0；详见 docs\真实数据复评与重标.md）
#     外部带标签复评（dataset.json / CSV；角色 validation / test / development）
& $py -m newsig.scripts.eval_hv9_external --src 'D:\MenSAD\_work\ds_preview' --role development --out reports\external_ds_preview
#     阈值重标（validation 才建议 --apply；test 会被拒绝；--apply 仅写 advisory sidecar，不覆盖 hv9_policy.json）
& $py -m newsig.scripts.calibrate_hv9 --src D:\path\to\val_dataset --role validation --out reports\recal_val
& $py -m newsig.scripts.calibrate_hv9 --src D:\path\to\val_dataset --role validation --force --apply
#     无标签录制筛查（SigMF / mat / npz；20 ms 切片；超误收线退出码 1）
& $py -m newsig.scripts.eval_real --dir D:\path\to\recordings --out reports\real_check
# 13) 清洗数据增强口径 hv9_clean（v0.4.0 实验版；默认仍为 hv9；详见 reports\cleaning_results.md）
#     导入清洗数据清单/发布包缓存 → 训练（生成 artifacts\hv9_clean.pkl）→ 回归评测 / 短片门槛核验
& $py -m newsig.scripts.import_cleaning 'D:\信号清洗\用于筛选' 'D:\MenSAD\_data\civil\_zips'
& $py -m newsig.scripts.train_cleaning
& $py -m newsig.scripts.train_cleaning --test
& $py -m newsig.scripts.check_short
#     单条推理（可缺中心频率；缺 fc 自动走波形路径）
& $py -m newsig detect <file.mat> --profile hv9_clean

# 14) 九族融合筛选实验版 hv9_fusion（v0.5.0；默认仍为 hv9；详见 reports\fusion_results.md）
#     依赖本地 hv9_clean.pkl、hv9_family.pkl、hv9_feats 缓存与 cleaning.npz（按上面 11–13 步重建）
& $py -m newsig.scripts.train_fusion              # 训练 + 验证集评估 → artifacts\hv9_fusion.pkl / reports\fusion_validation.json
& $py -m newsig.scripts.train_fusion --test       # 不训练，直接测试集回归 → reports\fusion_test.json
& $py -m newsig.scripts.train_fusion --annotations docs\field_samples.csv   # 追加已核实现场样本（仅 train）
& $py -m newsig detect 'D:\MenSAD\_work\ds_preview\link16\high_value\0000.mat' --profile hv9_fusion

# 15) 第四轮 IQ 数据清洗仿真实验外部评测（v0.6.0；数据/官方软件在 data\iq4，不入库；详见 reports\iq4_external.md、reports\iq4_adapt.md）
#     数据：data\iq4\raw\三项清洗工作台\01_IQ数据清洗\方案三_神经网络自适应门限\第四轮IQ数据清洗仿真实验\输入数据\批次{1,2,3}\原始IQ（120 MAT / 3000 块）
#     零样本对照（6 口径 × 3000 块，约 26 min）：
& $py -m newsig.scripts.eval_iq4_external --out reports\iq4_external --workers 7
#     域自适应（批 1+2 训练 → 批 3 盲测，约 2 min）：
& $py -m newsig.scripts.adapt_iq4_external --out reports\iq4_adapt
```

## 9 族高价值识别结果（v0.4.0，`profile="hv9"` 标准口径 / `hv9_proto` 协议仿真口径；验收线来自数据生成要求）

| 指标 | 独立测试集（512 条） | 验证集（512 条） | ds_preview（96 条） | 验收线 |
|---|---|---|---|---|
| 高价值命中 Pd（全体） | **352/352 = 100.0%** | 351/352 = 99.7% | **72/72 = 100%** | — |
| Pd@0/−5 dB | **100.0%** | 100.0% | 100.0% | ≥95% |
| Pd@−10/−15 dB | **100.0%**（−15 dB 88/88） | 99.4%（−15 dB 87/88） | 100.0% | ≥80% |
| 普通类误收率 | **0/160 = 0.0%** | 0/160 = 0.0% | **0/24 = 0.0%** | ≤1% |
| 型号正确率（族精确） | **93.8%**（330/352） | 93.7%（329/351） | 97.2%（70/72） | ≥90% |
| 可分辨型号正确率¹ | **99.4%**（330/332） | 98.8%（329/333） | 100.0%（70/70） | — |
| 无法判定率 | **0.0%** | 0.0% | 0.0% | ≤5% |

¹ 可分辨型号正确率：Link4A/Link22 在高带 225–400 MHz 的数据生成参数完全相同（同波形），只能按高带窄带数据链先验归并为 Link4A；
因此把高带 Link22 真值（测试集 20 条、验证集 18 条、预览集 2 条）记为同波形不可分辨样本，剔除后单独统计；原始「型号正确率」口径不变。
各高价值族（测试集，每族 32 条；starlink / spy6 含 fs 封顶样本故各 64 条）：Link16 32/32、HaveQuick 32/32、Starlink 64/64、
SPY-6 64/64、SPY-1D 32/32、Entel FM 32/32、Link22 32/32（族精确 37.5%，可分辨 100%）、Link11 32/32（族精确 93.8%）、Link4A 32/32。
验证集仅 1 条漏检（`entel_fm/0283` @−15 dB）；测试集 0 漏检、0 误收。详见报告与 `docs/实施方案_v2.md` §5。
对比：旧民用口径（`profile="civil"`，只认 entel_fm/starlink 为高价值）在 ds_preview 上 0/72；
MenSAD 现版工具在 ds_preview 上 Pd@0/−5 52.8%、Pd@−10/−15 33.3%、型号 71.0%。
报告：`reports/hv9_test.md` / `reports/hv9_val.md` / `reports/hv9_preview.md`（旧 civil 基线 `reports/hv9_preview_newsig.json`）。

### 协议仿真口径 `hv9_proto`（v0.4.0；Link4A=2FSK、Link22=QPSK；生成器 `--protocol-mod`）

| 指标 | 协议测试集（512 条） | 协议验证集（512 条） | 协议预览集（64 条） | 验收线 |
|---|---|---|---|---|
| 高价值命中 Pd（全体） | **352/352 = 100.0%** | 351/352 = 99.7% | **48/48 = 100.0%** | — |
| Pd@0/−5 dB | **100.0%** | 100.0% | 100.0% | ≥95% |
| Pd@−10/−15 dB | **100.0%**（−15 dB 88/88） | 99.4%（−15 dB 87/88） | 100.0% | ≥80% |
| 普通类误收率 | **0/160 = 0.0%** | **0/160 = 0.0%** | **0/16 = 0.0%** | ≤1% |
| 型号正确率（族精确） | **99.4%**（350/352） | **99.15%**（348/351） | **100.0%**（48/48） | ≥90% |
| 可分辨型号正确率 | **99.4%**（350/352） | **99.15%**（348/351） | **100.0%**（48/48） | — |
| 无法判定率 | **0.0%** | 0.0% | 0.0% | ≤5% |

协议口径下 Link22 族精确：测试 30/32 = **93.8%**（标准口径 12/32 = 37.5%）、验证 29/32 = 90.6%；
残留型号错误：测试 link22→link4a 1、link22→link11 1；验证 link22→link4a 1、link22→link11 2；验证集唯一漏检 `entel_fm` @−15 dB（判 ordinary_noise）。
协议预览集 64 条为非窄带子集（6 HV + 2 普通：link16/havequick/starlink/spy6/spy1d/entel_fm + ordinary_fm/ordinary_noise；窄带 4 族无 proto 预览集，由 proto test/val 覆盖）。
说明 `--protocol-mod` 的 FSK/QPSK 差异可被 6 条调制特征区分（`mod_c2 / mod_c4 / mod_peak_sep_* / mod_peak2_ratio / mod_peak_off_frac`，见 `features/hv9.py` MOD 组）。
报告：`reports/hv9_proto_test.md` / `reports/hv9_proto_val.md` / `reports/hv9_proto_preview.md`。

v0.6.0 变更（第四轮 IQ 数据清洗仿真实验外部评测；默认口径与识别指标不变）：
1. **跨生成器外部评测**：新增 `newsig/scripts/eval_iq4_external.py`，读取 `hq-liu123/iq-cleaning-simulation` 第四轮 120 个 MAT（5 族 link4a/link11/link16/link22/starlink × 4 SNR × 2 主种子 × 25 块 × 3 批 = 3000 块；MAT 含 `iq`/`fs`/`blockSamples`/`snrDb`/`labels`，**无 fc**；块长 7.8–188.7 ms），按块调用 `pipeline.analyze(block, fs, fc=None, profile=...)`，对照官方 V2.0/V1.0 清洗口径；报告 `reports/iq4_external.{json,md}`（1578.6 s，7 进程）。
2. **零样本结果**：六口径整体准确率 63.37%–75.90%（`civil` 75.67%、`hv9` 63.37%、`hv9_proto` 64.63%、`hv9_clean`/`hv9_fusion` 75.90%、`hv9_standard` 74.77%），均明显低于官方 V2.0 **99.60%**（V1.0 95.67%）：窄带 4 族保留率 0%，`hv9` 对 Starlink 误留 451 块（噪声剔除率 79.53%）。结论：跨生成器/跨块长/无 fc 条件下现有 9 族模型不能直接用于第四轮清洗判决。
3. **域自适应实验**：新增 `newsig/scripts/adapt_iq4_external.py`（批 1+2 训练 2000 块 → 批 3 盲测 1000 块；120 维 = hv9 88 + meta 2 + 物理 14 + 文件内相对 16）：盲测准确率 **96.70%**、信号保留率 **87.97%**、噪声剔除率 **99.86%**（误删 32 / 误留 1；−8/0/+8 dB 全 100%，−16 dB 保留率 55.56%，Link4A 保留率 67.24%）；型号严格正确率 100%（234 块，存在 fs→族泄漏）；报告 `reports/iq4_adapt.{json,md}`。仍低于官方 V2.0，且未接入默认口径/页面（`data/iq4`、官方软件均不入库）。
4. **测试与交付**：新增 `tests/test_iq4_external.py`（5 条，纯合成 MAT）；全量 **110 条**单元测试（pytest **110 passed**）；版本号 0.6.0；交付页、`docs/实施方案_v2.md`、`docs/使用说明_桌面版.txt`、`docs/推送说明.md`、桌面版与发布包（`dist\newsig交付工作台-v0.6.0-win64.zip`）同步重建。

v0.5.0 变更（九族融合筛选实验版 `hv9_fusion` + 现场样本标注 + 需求差距分析；默认口径与标准指标不变）：
1. **融合筛选模型**：`newsig/hv9/fusion.py`（`FusionAnalyzer`：完整输入 88 维 / 缺频 84 维两路 HistGradientBoosting + 与 `hv9_clean` 先验/二分类等权融合；完整输入二次筛选 `0.60`、缺频门槛 `0.72`、短片复核沿用 `hv9_clean`；`load_fusion` 带签名校验；产物 `hv9_fusion.pkl` 约 44 MB **不入库**）；`scripts/train_fusion.py`（训练 / `--test` 回归 / `--annotations`）；`pipeline` / `cli` / `serve` / `eval_hv9_external` / 页面 / 打包接通 `hv9_fusion`；`packaging/newsig_workbench.spec` 可选打 `hv9_fusion.pkl`。
2. **现场样本标注**：`scripts/field_samples.py` + `docs/field_samples.csv` 模板（路径、录制、split、verified、family、purpose、fs/fc、电离层/对流层分组；`verified=1` 才参与；用途/环境仅用于分组权重，**禁止直作特征**；新增样本只进训练，validation/test 只做隔离检查）。
3. **需求差距分析**：`docs/screening_gap_analysis.md`（对照需求规格书 BZGJZSX-1..3 / FBZGJZSX 与验收表 P-ZHZL-QXYSX-1..7 及指南；明确当前为监督式九族分类对照，非 MemSAD/ObsNet 路线；给出联调次序与验收口径待确认事项）。
4. **回归结果**：见上「九族融合筛选实验版」表；默认 `hv9` / `hv9_proto` / `civil` 与 `hv9_clean` 指标不变；**缺频普通误收 6.25% 未过自动发布验收**。
5. **验收核对（v0.5.0 增补，2026-12-25）**：`newsig/eval/contract_audit.py`（`eval_hv9_external` 输出新增 `contract_audit` 字段：参考准确率 = 正确自动判决 / 全部有效记录、仅 `SNR ≥ 5 dB`、按五类业务分别核对；标签缺失/重复/真值冲突单列；仅 `test` 角色且证据齐全时才比较 96%，不自动签发合格结论）；`reports/contract_screening_audit.md`（依据合同第 2 页与需求规格说明表 3 核对现有测试记录：SNR ≥ 5 dB 仅 Java-Starlink 24 条且全为正例，**合同第⑤项 96% 暂不能核定**；给出逐项判定边界，未调整识别模型）；`tests/test_contract_audit.py`（3 条）。
6. **测试与交付**：新增 `tests/test_fusion.py`（2 条：现场样本标注校验、`hv9_fusion` 在线/批量判定一致；模型缺失时跳过），全量 **110 条**通过；版本号 0.5.0；README、`docs/实施方案_v2.md`、`docs/使用说明_桌面版.txt`、`docs/推送说明.md`、`reports/fusion_*`、交付结果页与桌面版发布包同步重建。

v0.4.1 变更（上传健壮性 + CI/仓库可复现；默认口径与识别指标不变）：
1. **上传上限与流式落盘**：`newsig/serve.py` 新增 `MAX_UPLOAD_BYTES = 1 GiB`（原整包上传受 `MAX_URL_BYTES = 64 MiB` 限制），上传改为分块流式写临时文件（`_read_upload_to_temp` → `analyze_upload_file`），不整块进内存；超限返回 HTTP 413（`文件过大（… MB > 上限 1024 MB）`）、不支持后缀/格式返回 400，错误 JSON 带 `name`；保留旧 `analyze_upload(data, name, ...)` 兼容；`/api/health` 增 `max_upload_bytes`/`max_url_bytes`。
2. **keep-alive 连接隔离**：请求体超 `MAX_URL_BYTES`（或上传处理失败）时服务端置 `close_connection` 并在响应中带 `Connection: close`，修复同一 HTTP/1.1 长连接上「前一个文件过大 → 后一个文件 `ConnectionAbortedError` / 页面 `Failed to fetch`」的连带失败。
3. **错误可读**：`newsig/io.py` 对 `.mat v7.3`（HDF5）给出明确 `ValueError`（提示转 v5/`.npy/.npz`）；页面上传失败显示 `文件名：原因`、网络错误与业务错误区分提示、`失败/警告 N 项` 汇总、单文件 ≤ 1 GB 说明（更大的文件用「选择本机目录 / 文件」由服务端直读）。
4. **CI 全绿 / 开箱可跑**：`.gitignore` 放行 4 个核心口径产物入库（`family_v1.pkl` 2.95 MB、`openset_v1.npz` 0.13 MB、`hv9_family.pkl` 4.61 MB、`hv9_family_proto.pkl` 3.83 MB，合计 ≈ 11.5 MB）；其余大产物（`hv9_clean.pkl`、`detector_*.npz`、`dualpath_v1.{pt,onnx}`、`hv9_feats/`、`/data/`）仍不入库。GitHub Actions（Python 3.11 / 3.12）全量测试转绿；克隆后 `python -m pytest tests -q` 与工作台主路径无需本地训练即可运行。
5. 测试：`tests/test_serve.py` 新增 3 条（上传上限/命名错误/连接隔离、`analyze_upload_file` 与 v7.3 明确报错），全量 **96 条**通过；版本 0.4.1；桌面版与发布包 `dist\newsig交付工作台-v0.5.0-win64.zip` 重建。

v0.4.0 变更（协议仿真 + 真实数据复评与重标；标准口径指标不变）：
1. **协议仿真数据（opt-in）**：`data/gen_hv9.py` 新增 `--protocol-mod`（`_fsk` 连续相位 2FSK h=1.0 / `_qpsk` 半符号平滑；link4a→2FSK、link22→QPSK、link11/ordinary_digital 保持 BPSK；dataset.json 记 `protocol_mod`）；生成 `data/hv9_{train,val,test}_proto`（640/128/128）；标准数据与口径不变。
2. **88 维特征**：`features/hv9.py` 新增 MOD 6 维（总 88 维；`build_hv9_features.py` 同步；特征缓存全量重建）；`hv9/rules.py` 不改；`hv9/analyzer.py`：`HV9Policy` 增 `temperature`（温度缩放，1.0=不变）与 `protocol`；`load_hv9_defaults/analyze_hv9` 增 `protocol=`（`hv9_proto` 加载 `hv9_family_proto.pkl` / `hv9_policy_proto.json`）；`metrics.py`：`identifiable` 覆盖（协议口径全部样本可分辨）与 MD 说明；`train_hv9.py`：`--protocol`（4 类子集训练/评测，写 `hv9_proto_*` 报告与 `hv9_family_proto.pkl` / `hv9_policy_proto.json`，策略 `type_prior=False`、`version="v0.4.0-proto"`）。
3. **协议结果（全部 PASS）**：见上表；标准口径（`hv9`）复训 88 维后指标不变（测试 352/352、验证 351/352、预览 72/72，误收 0；`hv9_family.pkl`/`hv9_policy.json` 版本 v0.4.0）。
4. **真实数据复评与重标**：`newsig/hv9/sigmf.py`（SigMF cf32/ci16 LE/BE、fc 回退、分片、mat/npz 回退）、`scripts/eval_hv9_external.py`、`scripts/eval_real.py`、`scripts/calibrate_hv9.py`；角色护栏与 advisory sidecar（`hv9_policy_recal.json` / `hv9_temperature.json`，不覆盖 `hv9_policy.json`）；`docs/真实数据复评与重标.md` 含 Runbook 与演示结果；`reports/external_ds_preview.*`、`reports/recal_ds_preview.*`、`reports/real_demo_ordinary_noise.*`、`reports/real_demo_java_validation01.*`。
5. **接入与打包**：`pipeline.analyze(..., profile="hv9_proto")`；`serve.py` 增加 `hv9_proto` 口径与快捷入口「9 族协议测试集（hv9_test_proto）」；CLI `--profile` 增 `hv9_proto`；工作台「识别口径」下拉增「9 族·协议仿真（Link4A=2FSK、Link22=QPSK，可区分高带两族）」，结果按 `prof` 渲染；`packaging/newsig_workbench.spec` 增打 `hv9_family_proto.pkl` / `hv9_policy_proto.json`（及存在时的重标 sidecar）；重建桌面版 v0.4.0 与 `dist\newsig交付工作台-v0.4.0-win64.zip`。
6. 测试新增：`tests/test_hv9.py` 扩充（88 维、协议特征 FSK/QPSK 可区分、温度/type_prior、协议 policy）、`tests/test_serve.py`（页面协议选项与 `hv9_proto` 口径）、`tests/test_realdata.py`（8 条：SigMF、外部评测、无标签筛查、重标角色/样本护栏与 NLL/温度）；全量 **90 条**通过；版本号 0.4.0；README、`docs/实施方案_v2.md`、`docs/使用说明_桌面版.txt`、`docs/真实数据复评与重标.md`、报告与桌面版发布包同步重建。

### 清洗数据增强口径 `hv9_clean`（v0.4.0 实验版；默认仍为 `hv9`）

在 `D:\信号清洗` 清洗数据（`screening-civil-iq-20261208` 发布包缓存 + `iq-cleaning-simulation` 用于筛选清单；同频普通样本/短片/缺中心频率）与既有外部数据上训练的实验版筛选模型：
`newsig/hv9/clean.py`（`CleanAnalyzer` / `load_clean` / `short_score`）、`newsig/scripts/{import_cleaning,train_cleaning,check_short}.py`、`tests/test_cleaning.py`；
产物 `newsig/artifacts/hv9_clean.pkl`（约 40 MB，含 200 棵 ExtraTrees + 二分类复核器；**不入库**，需本地训练重建）。

- 入口：CLI `--profile hv9_clean`；工作台「识别口径 → 9 族·清洗数据增强（实验版）」（页面口径选项已接入 `isHV9` / `profileLabel` / 判定详情）；`pipeline.analyze(..., profile="hv9_clean")`。
- 能力：缺中心频率自动走波形路径（`route=waveform`、`quality_flags=["no_fc"]`，84 维 ExtraTrees 九族总分与二分类得分等权融合，按 0.70 门槛/采样率可行性筛选，关闭缺频时的强制型号归并）；完整输入保留 `hv9` 判定并加 88 维二分类二次筛选（`gate_score`/`type_score`，冲突进复核）；短片（`< 0.02*fs`）以归一化自相关 `short_score` 做尺度不变门槛，弱证据自动入选转 `evidence_insufficient`（待复核，按漏检计）。
- 回归结果（2026-12-23，详见 `reports/cleaning_results.md`、`docs/hv9_improvement_plan.md`）：原九族完整输入指标不变（352/352、0/160）；模拟缺 fc 普通误收 64/160 → 12/160、MenSAD 完整误收 12/52 → 3/52；MenSAD 模拟缺频命中 7/20 → 20/20（正确定型 0→20）；Java 实际缺频命中 122→68（正确定型 0→68，转复核 54）；原九族缺频测试命中 325→324、误收 64→12（7.5%，仍高于 1% 目标）、正确定型 220→296（91.4%）；低两档 SNR 命中略降、高两档回升。
- **未过自动发布验收**：原九族缺频测试误收 7.5% > 1%；Java 测试集已参与阶段性检查，数字属回归结果非盲测；短片白噪声门槛仅验证过 240 MHz 白噪声分布；独立采集批次/同采样率短片普通通信/有色噪声/缺频困难负例尚缺。默认口径仍为 `hv9`，`hv9_clean` 为 opt-in 实验版。

### 九族融合筛选实验版 `hv9_fusion`（v0.5.0 实验版；默认仍为 `hv9`）

在 `hv9_clean` 基础上增加两套多分类梯度提升树与二次筛选：完整输入 88 维、缺中心频率 84 维（去掉 4 个显式元数据字段）；缺频时候选族内排序保留原 `hv9_clean` 先验，入选分数由两路等权融合；完整输入要求 `hv9` 判定与融合分数同时通过（`0.60`），缺频门槛 `0.72`（验证集选择），短片复核沿用。实现：`newsig/hv9/fusion.py`（`FusionAnalyzer` / `load_fusion`）、`scripts/train_fusion.py`、`scripts/field_samples.py`、`docs/field_samples.csv`（现场样本标注模板：用途 通信/探测/干扰/侦查/监测，`verified=1` 才参与，按用途与电离层/对流层分组加权，禁止用途直作特征）、`docs/screening_gap_analysis.md`（对照需求规格书/指南的差距与联调次序）；产物 `newsig/artifacts/hv9_fusion.pkl`（约 44 MB，**不入库**，需本地训练，运行依赖 `hv9_clean.pkl`、`hv9_feats` 缓存与 `cleaning.npz`）；测试 `tests/test_fusion.py`（2 条，模型缺失时跳过）。

- 入口：CLI `--profile hv9_fusion`；工作台「识别口径 → 9 族·融合筛选（实验版）」（按 `prof` 渲染「待复核」等）；`pipeline.analyze(..., profile="hv9_fusion")`；`eval_hv9_external --profile hv9_fusion`。
- 回归结果（2026-12-24，`reports/fusion_results.md`；clean → fusion）：九族完整 命中 352→352/352、定型 330→330、误收 0→0/160、待复核 0→0；九族缺频 命中 324→**327**/352、定型 296→**300**、误收 12→**10**/160、待复核 16→**11**；民用完整 20→20/20（误收 3→3/52、复核 12→9）；民用缺频 20→20/20（误收 2→2/52、复核 2→2）；Java 短片 68→68（复核 54）；未见普通完整误收 4→4/96（复核 28）；未见普通缺频误收 0→0/96（复核 17→39）。
- 验证集（`reports/fusion_validation.json`）：九族完整 351→351/352、定型 329→**330**；九族缺频 命中 329→**331**/352、定型 309→**311**、误收 7→7/160、复核 23→**12**；民用完整 20/20（误收 1→0）；民用缺频 18/18；Java 短片 49/49。
- **未过自动发布验收**：九族缺频误收 10/160 = 6.25% > 1% 目标；未见普通缺频待复核由 17 增至 39（不能称全部自动排除）；Java 测试集参与阶段性检查（回归结果非盲测）；训练含 3017 条仿真/清洗数据（九族 2336 + MenSAD 276 + Java 405）；**不能从文件名/用途推断**，现场样本需逐段人工核实；真实数据到位前不外推。默认口径仍为 `hv9`/`hv9_proto`，`hv9_fusion` 为 opt-in 实验版。

## 历史开发集结果（v0.2.6 口径留档；工作台不再预置这些数字，仅用于研发记录）

| 指标 | 结果 | Wilson 95% CI |
|---|---|---|
| 高价值召回（族精确命中） | 118/120 = **98.3%**（entel_fm 78/80，starlink 40/40） | [0.9413, 0.9954] |
| 普通信号误报率 | 1/300 = **0.33%**（ordinary_fm/0042） | [0.0006, 0.0186] |
| 未见类拒识率 | 96/96 = **100%** | [0.9615, 1.0] |
| 各 SNR 命中（−15/−10/−5/0 dB） | 30/30 · 30/30 · 30/30 · 28/30 | — |
| 各 SNR 误报（−15/−10/−5/0 dB） | 0/75 · 0/75 · 1/75 · 0/75 | — |
| 证据不足/不确定 | 6 | — |
| 评测耗时 | 55.5 s（10 进程） | — |

> 这是**开发集数字**（设计 §11.1 允许用开发集调参），不是认证结论。
> 认证需使用未参与调参的 validation（Java-Starlink 103 块）、独立合成分层与真实录制数据。

v0.3.1 变更（9 族识别率提升：判定层升级 + 训练数据扩增；不改变页面/接口）：
1. **高价值聚合判定**：`HV9Policy` 新增 `t_hv`（高价值聚合概率门槛，判定 `P(hv|可行) ≥ t_hv 且 ≥ P(ordinary)`），型号取可行高价值族中概率最大者；不再用单类 maxp 直接卡高价值（旧规则在低 SNR 高价值概率分散时误拒，如 Link11/Link4A @−15 dB、Starlink/SPY-1D 被分散概率压到 `unknown_signal`）；普通/噪声/未知分支保留 `t_low`/`t_noise` 语义；置信度：高价值 = P(hv|可行)。
2. **高带 Link4A/Link22 同波形先验**：`hv9/rules.py` 新增 `TYPE_PRIOR_PAIRS`、`resolve_type()`（高带 225–400 MHz 两类同时可行且模型在两者间时归并 Link4A）与 `is_confusable_truth()`；`hv9/metrics.py` 新增 `type_acc_identifiable`（可分辨型号正确率，剔除高带 Link22 真值）并在各报告/Markdown 中单列；原始 `type_acc` 与验收线不变。
3. **训练数据扩增**：重新生成 `data/hv9_train`（`--per-snr 40 --seed 1001`，1120 → 2240 条）；val/test 保持原样本（512 条）用于同口径对比；`t_hv` 在验证集网格标定（0.4–0.8 同分，按贴近 0.60 取 **0.60**）。
4. **结果（全部 PASS）**：测试集 512 条 **352/352 = 100%**（−15 dB 88/88）、误收 0/160、型号 93.8%（可分辨 99.4%）；验证集 351/352 = 99.7%（仅 entel_fm/0283 @−15 dB 漏检）、误收 0、型号 93.7%（可分辨 98.8%）；ds_preview 96 条 72/72 = 100%、误收 0/24、型号 97.2%（可分辨 100%）。旧 v0.3.0 基线：测试 350/352、验证 345/352、ds_preview 型号 94.4%。
5. 特征/规则/接口/页面/桌面版均沿用 v0.3.0（模型重训，产物 `hv9_family.pkl` / `hv9_policy.json` 版本 v0.3.1）；测试新增 3 条（类型先验归并、聚合判定与先验、可分辨型号口径），全量 **74 条**通过；版本号 0.3.1，README、`docs/实施方案_v2.md`、`docs/使用说明_桌面版.txt`、报告与桌面版发布包同步重建。

v0.3.0 变更（9 族高价值口径 + 独立 hv9 路径 + 页面/服务/桌面版接入）：
1. **9 族高价值口径**：`taxonomy.py` 增加 `HV9_HV_CLASSES`（link16 / havequick / link22 / link11 / link4a / starlink / spy6 / spy1d / entel_fm）与 `HV9_ORDINARY_CLASSES`（ordinary_fm / ordinary_digital / ordinary_noise / ordinary_tone / ordinary_ofdm），作为单一真源；规格 `newsig/data/family_specs.json` 与数据生成要求一致，生成器移植为 `newsig/data/gen_hv9.py`（CLI：`python -m newsig.data.gen_hv9`）。
2. **独立特征/规则/分析器**：`features/hv9.py`（v0.3.0 为 82 维：元信息 4 + 谱形 18 + PSD 21 + 包络 13 + 时频 12 + 梳状 14；v0.4.0 增调制 6 维共 88 维；含跳速/跳信道数/脉冲数/脉宽/周期/带内 SNR/占用带宽等，无 sklearn/torch 依赖）；`hv9/rules.py`（fc/fs 可行域、b95 规格区间、结构/类型校验）；`hv9/analyzer.py`（`analyze_hv9` / `HV9Analyzer` / `HV9Policy`：高概率命中 + 规格校验 + 单/多信号统一结构）；`hv9/metrics.py`（验收指标、按族/按 SNR/按真值、PASS/FAIL 判定、Markdown 报告）。
3. **数据与训练**：`data/hv9_train`（1120 条 14 类 × 4 SNR × 20）+ `hv9_train_cap`（96 条 starlink/spy6 fs 封顶）、`hv9_val`/`hv9_test`（各 512：基础 448 + 封顶 64）；特征缓存 `scripts/build_hv9_features.py` → `artifacts/hv9_feats/`；`scripts/train_hv9.py`（14 类 HistGradientBoosting + 验证集阈值/类型规则标定 → `artifacts/hv9_family.pkl` 3.67 MB、`hv9_policy.json`；`t_low=0.55`；同时写出 `reports/hv9_{train,val,test,preview}.{json,md}`）。
4. **识别率（全部验收线 PASS）**：测试集 512 条 350/352 = 99.43%（Pd@0/−5 100%、Pd@−10/−15 98.86%、−15 dB 86/88=97.7%）、误收 0/160、型号正确率 93.4%、无法判定 0；验证集 345/352 = 97.16%（Pd@0/−5 97.16%、Pd@−10/−15 98.86%）、误收 0、型号 90.7%；ds_preview 96 条 72/72 = 100%、误收 0/24、型号 94.4%。对比：旧 civil 口径在 ds_preview 上 0/72；MenSAD 现版工具在 ds_preview 上 Pd@0/−5 52.8%、Pd@−10/−15 33.3%、型号 71.0%（报告 `reports/hv9_preview.md` 与 `reports/hv9_preview_newsig.json`）。
5. **接入**：`pipeline.analyze(..., profile="civil"|"hv9")`（`hv9` 委派 `analyze_hv9`；默认仍 `civil` 兼容旧接口）；`serv`/`analyze_paths`/`analyze_upload` 增加 `profile` 参数；CLI `detect`/`multi` 增加 `--profile`；交付工作台「自选数据」新增 **识别口径** 下拉（默认 9 族高价值，可切旧民用口径），结果表/KPI/判定/证据/推理演示/算法说明全部按 `prof` 渲染（9 族口径下展示规则校验与结构证据，不再依赖旧 civil 的 b95/fc 守卫），`算法说明` 视图改为 9 族方法/规则/模块地图/边界（仍不含评测数字），页面 hash 路由保持 `#/run` 等；`reports/` 数字不进入页面。
6. **桌面版**：`packaging/newsig_workbench.spec` 增打 `hv9_family.pkl` / `hv9_policy.json` / `newsig/data/family_specs.json`；重建 `dist\newsig交付工作台\` 与 `dist\newsig交付工作台-v0.3.0-win64.zip`；`docs\使用说明_桌面版.txt` 同步 9 族口径与口径切换说明。
7. 测试：新增 `tests/test_hv9.py`（6 条：taxonomy 单一真源、规则可行域与类型校验、88 维特征有限性与噪声/跳频可区分、验收指标与 Markdown、`analyze_hv9` 结构与噪声、serve hv9 口径；后 2 条在缺训练产物时自动跳过）与 `test_serve.py` 的 `test_page_hv9_profile_wiring`，全量 **71 条** pytest 通过；版本号 0.3.0。
8. 清理：`features/spectrum.py` 抽出可复用的 Welch/带宽/分位工具供 hv9 复用（旧 39 维特征数值不变）；删除首轮旧命名报告 `reports/hv9_hv9_*`；`.gitignore` 的 `data/` 改为 `/data/`（避免误忽略 `newsig/data/`）。

v0.2.13 变更（桌面版交付工作台：打包为 Windows 原生窗口应用，不打开浏览器；不改变算法主路径）：
1. **桌面应用**：新增 `newsig/app.py`——进程内启动本机分析服务（随机空闲端口）+ pywebview（Edge WebView2）原生窗口加载交付工作台 `http://127.0.0.1:{port}/?app=1`；窗口关闭即停服务；`python -m newsig app`（`cli.py` 新增 `app` 子命令；`--no-gui` 只起服务用于调试/自动化）。窗口默认 1400×920，`window_geometry()` 按屏幕 DIP 自适应并居中（宽 ≤ 屏幕 94%、高 ≤ 82%，给任务栏留余量，不低于最小尺寸 1120×700）。
2. **打包**：`packaging/newsig_workbench.spec`（PyInstaller onedir、窗口化 `console=False`、`packaging/icon.ico`）+ `packaging/launch_app.py` 入口 + `packaging/make_icon.py` 图标生成 + `packaging/make_release.py` 发布收尾（同步 `docs\使用说明_桌面版.txt` 并打 zip）；页面与主路径 artifact 随包进 `_internal/`。产物 `dist\newsig交付工作台\newsig交付工作台.exe` 与 `dist\newsig交付工作台-v0.2.13-win64.zip`。冻结分支：`config.ROOT` 指向 `sys._MEIPASS`；`serve.shortcuts()` 用「程序目录」代替「仓库根目录」；文件夹选择框在冻结后改走自身 exe 的 `--pickdir <初始目录> <临时文件>` 子进程（窗口化 exe 无 stdout）。
3. **页面桌面模式**：`?app=1` 时隐藏「打开实时工作台」与离线引导面板，顶栏 chip 改「桌面版 · 本机离线」、状态栏改「本地桌面应用 · 0 外网请求」，服务异常文案改为「请重启桌面应用」；其余数据驱动语义不变。
4. 测试：新增 `tests/test_app.py`（窗口地址、窗口尺寸自适应与居中、`--pickdir` 文件回传、冻结 `_ask_directory`、冻结 ROOT/快捷入口、打包入口与 spec 清单、启动/打包 bat 与发布打包）+ `tests/test_serve.py` 桌面模式标记与 hash 路由回归，全量 **64 条** pytest 通过；版本号 0.2.13。
5. 修复：页面 hash 路由由 `#run` 改为 `#/run`（视图元素 id 仍为 `run`），避免 Chromium/WebView2 把 hash 当锚点滚动到视图元素——曾在较矮窗口打开时自动滚到页底、页头说明被顶栏遮住；旧式 `#run` 深链仍兼容；新增回归测试 `test_page_hash_routes_avoid_anchor_scroll`。
6. 修复打包易误点：PyInstaller 中间产物不再落在项目 `build\`（改用 `--workpath "%TEMP%\newsig_build"`，`打包桌面版.bat` 已内置），避免运行到缺 `_internal` 的中间 exe 而报「Failed to load Python DLL ... python312.dll」；新增根目录 `启动桌面版.bat`、`打包桌面版.bat`，使用说明源文件入库 `docs\使用说明_桌面版.txt`（随 `make_release.py` 同步进 dist 与 zip）。

v0.2.12 变更（数据驱动工作台：删除全部预置结果，结果只来自本次运行；不改变算法主路径）：
1. **唯一数据源 = 本次运行**：交付工作台不再内嵌 `reports/*.json` 的 12 个评测视图（高价值识别 / 外部验证 / 多信号检测器 / 开集·消融·神经路径 / 版本演进 / 算法架构 / 边界与后续 / 复现与报告 等全部移除），页面不再出现任何预置评测数字（98.3%、117/120、46/103、63/122、516 条等）。
   页面体积 525 KB → **117 KB**，只保留展示映射（`metaData`：reason / family / short）与静态文案。
2. **新增数据驱动的结果视图**：`结果总览`（KPI：记录数 / 判为高价值 / 高价值命中 / 漏检 / 普通误报 / 未见拒识 / 平均置信度 / 累计耗时；按 SNR、按真值族、判定原因、置信度分布；漏检 / 误报明细；本次运行口径）、`结果明细`（筛选：搜索 / 真值 / SNR / 结果，动态重建下拉；分页 50/页；点行看完整判定 / 证据 / 概率 / 融合表；CSV / JSON 导出）、`推理演示`（样本列表 / 标签计数 / 搜索全部来自本次运行；无自动选中、无自动运行；6 步流水线 + 详细判定）。
   未运行时三个视图均为空态（「尚未运行分析」+ 去「自选数据」按钮）；运行中清空旧结果；完成后若仍停留在「自选数据」则自动跳到「结果总览」。
3. **算法说明**：新视图（方法流程 / 设计原则 / 模块地图 / 使用边界 / 运行与复现），只讲方法与工程实现，**不含任何评测数字**；原 hero、对比表述、报告索引等一并移除。
4. **默认落地与侧栏**：`current()` 兜底 `run`；侧栏 5 项（自选数据 / 结果总览 / 结果明细 / 推理演示 / 算法说明）；底部改为中性运行信息（评测样本「不预置」/ 单元测试 N 项 / 本机服务自动检测 / 版本）；状态栏实时显示「本次运行：N 条 · 用时 X s / 尚未运行」。
5. 生成器重写为数据驱动（`render()` 不再读 `reports/`）；`serve.py` 的 `/api/health`、`/api/ls`、`/api/analyze`、`/api/analyze_upload`、`/api/pickdir` 接口不变；`tests/test_serve.py` 更新为数据驱动回归（无预置数字 / 空态 / 唯一数据源 / 演示不自动运行 / 算法说明无评测数字），全量 **55 条** pytest 通过；版本号 0.2.12。

v0.2.11 变更（数据优先 + 视图收敛，不改变算法主路径）：
1. **数据优先**：打开交付工作台默认落在「自选数据」空态（无 hash 时 `current()/show()` 兜底改为 `run`，侧栏「工作台」把自选数据排第一），
   不再一进来就展示预置评测结果；必须由用户选择/上传数据并点「开始分析」后才出现结果。
   侧栏底部由常驻评测 KPI 改为中性运行信息（评测样本 516 条 / 单元测试 N 项 / 本机服务自动检测 / 版本）。
2. **推理演示不自动出结果**：进入视图时不再自动选首样本并自动运行（原 `setTimeout(runWB, 220)` 已移除）；
   先点选左侧样本，再按「▶ 运行分析」；未选样本点运行时提示「请先从左侧选择一条样本」。
3. **移除原「对比」视图**：删除该视图、`MENSAD` 对照数据表与 `compare_bars/compare_body`、概览对比卡、hero 快捷链接、
   复现索引对比报告行，以及「均略超 MenSAD」「反超 MenSAD」等对比表述；仅保留 MenSAD / 信号清洗 作为评测数据来源的说明。
4. 版本时间线与趋势图补 v0.2.11（8 点，v0.2.4 → v0.2.11）、「最近提交」回填本次提交号；`tests/test_serve.py` 新增
   `test_page_data_first_and_no_compare`（数据优先/无对比/演示不自动运行/侧栏无预置 KPI），全量 **54 条** pytest 通过。

v0.2.10 变更（自选数据目录选择修复 + 离线引导/自动重连，不改变算法主路径）：
1. 修复「自选数据」选择数据目录的体验：新增 **📂 选择数据目录…**（服务端弹出系统文件夹选择框，
   选中即自动加入待分析并打开浏览列表）、浏览列表头部 **✓ 选择当前目录（N 文件）** 一键整目录加入、
   目录/文件整行可点；移除路径中易误解的「＋整目录」逐行按钮；浏览器说明与「未加入路径」提示同步更新。
2. 修复服务未启动时目录浏览卡在「正在读取目录…」的问题：浏览器区改为明确的离线占位提示；
   新增离线引导面板（一键复制 `python -m newsig serve --open`、重新检测服务、直接打开实时工作台
   `http://127.0.0.1:8765/`、双击 `启动交付工作台.bat` 的说明），并**每 2 秒自动重连**，连接后自动加载上次目录。
3. `serve.py` 新增 `POST /api/pickdir`（启动独立子进程运行 tkinter `askdirectory`，`PYTHONIOENCODING=utf-8`，
   300 s 超时；返回 `{path}` / `{cancelled:true}` / `{error}`）；新增 `_ask_directory()` / `pick_directory()`。
4. 新增项目根 **`启动交付工作台.bat`**（UTF-8 代码页、按 `.venv` → `D:\MenSAD\.venv` → `python` 顺序找解释器、
   以 `%~dp0` 为工作目录运行 `-m newsig serve --open`，失败时 pause 显示原因）。
5. 交付页新增 v0.2.10 版本时间线条目与趋势图 7 点（v0.2.4 → v0.2.10）、「最近提交」回填本次提交号；
   `tests/test_serve.py` 扩充为 8 条（`/api/pickdir` 端点、启动器/离线引导、页面回归），全量 **53 条** pytest 通过。

v0.2.9 变更（交付工作台「自选数据」+ 本机分析服务，不改变算法主路径）：
1. 新增 `newsig/serve.py`：std-lib 本机 HTTP 服务（仅绑定 127.0.0.1），端点
   `/api/health`、`/api/ls`、`/api/analyze`、`/api/analyze_upload`，并提供交付页静态入口 `/`；
   `python -m newsig serve [--port 8765] [--open] [--no-build]`（`cli.py` 增加 `serve` 子命令）。
2. 交付页新增「自选数据」视图（`#/run`，v0.2.11 起为默认落地页）：
   - 上传文件（.mat/.npy/.npz 多选）或浏览本机目录（快捷入口：MenSAD 开发与测试、仅开集测试、
     仓库根目录、桌面、用户目录；可点选文件/目录加入待分析列表）；
   - 选项：单信号/多信号模式、检测器开关、策略阈值、采样率/中心频率缺省值、最多文件数、按路径推断真值；
   - 结果区：KPI 汇总、与内嵌报告同构的结果表（点行看完整判定/证据/概率/融合表）、错误提示、分页、
     CSV / JSON 导出；真值未知时显示「未标注」，不计入命中/误报；
   - 服务未启动时检测到离线，给出 `python -m newsig serve --open` 提示，其余 11 个视图保持离线可用。
3. 页面生成器 `build_delivery_page.py`：`render()` 可复用、`build(out=None)` 可指定输出路径；
   真值渲染扩展为 high_value / ordinary / noise / unseen / unknown；版本时间线与趋势图补 v0.2.9；
   页眉标注「单文件 · 可离线」、顶栏增加「⇪ 自选数据」快捷入口、状态栏增加本机服务连接状态。
4. 新增 `tests/test_serve.py`（6 条，数据无关：真值约定推断、目录浏览、路径展开与上限、
   合成噪声分析、HTTP 端到端、交付页回归），全量 **51 条** pytest 通过；版本号 0.2.9。
5. 修复 `newsig/__init__.py`、`pyproject.toml` 的中文双重编码乱码，并统一为 UTF-8。

v0.2.8 变更（检测器矩形高分辨率谱图 + 最佳检查点 + 独立测试折，不影响分析主路径）：
1. 诊断（v0.2.7）：96×96 谱图 + stride 4 下 GT 框高度 p10/50/90 仅 1/3.2/40.3 px，IoU@0.5 本质困难；
   频率轴 2× 分辨率后窄带框高度翻倍。
2. 谱图改为矩形 **192×96**（频率 192 × 时间 96）：`features/spectrogram.py::img_shape/parse_img_shape`，
   `data/multisig.py::boxes_to_xyxy`、`data/detector_data.py`、`models/detector.py`（encode/decode/
   `detect_boxes` 自动取 `model.meta["img_shape"]`）、`scripts/build_detector_data.py`（`--img-shape`、
   `--n-test`）全链路支持 `int | (H,W)`，旧 96×96 模型与接口保持兼容。
3. 检测数据集重建为 `newsig\artifacts\detector_v4.npz`（1600/400/**400**，192×96，356 s）；
   独立 test400 折只用于无偏评估，不参与选模。
4. `scripts/train_detector.py` 保存验证集最佳 epoch 权重（训练 mAP 在 0.08–0.16 间波动）：
   best_epoch 151，val400 mAP@0.50 **0.1598** / @0.75 0.0063（旧 96×96 同数据 0.1296 → **+23%**）；
   `scripts/eval_detector.py` 支持 `--split val|test` 与 `--thrs` 阈值扫描（报告写 sweep 表）。
5. 独立 test400 复现：mAP@0.50 **0.1557** / @0.75 0.0075（avg_pred 4.75 / gt 2.013），与 val 接近；
   thr=0.05 时 val/test 分别为 0.2018 / 0.1991。报告 `reports/detector_v1.{json,md}`（val）与
   `reports/detector_v1_test.{json,md}`（test）。
6. 默认 `score_thr` 保持 0.3（生产保守）；检测器仍偏弱，`analyze_multi` 默认路径保留能量分割回退。

v0.2.7 变更（检测器扩数据重训试跑 + 配置对齐，不改变分析主路径）：
1. `config.DetectorConfig` 与检测数据/训练脚本对齐：默认 `newsig\artifacts\detector_v3.npz`
   （1600 训练 + 400 验证，96×96）、200 epochs、lr 1e-3；脚本默认输出统一走 `config.ARTIFACTS`，
   `eval_detector.py` 新增 `--thr`。
2. 重训结果 `reports/detector_v1.{json,md}`（val 400，thr 0.3）：mAP@0.50 **0.1296**、mAP@0.75 0.0034，
   平均预测框 3.572 / 真值 2.0。另试 400 epochs / lr 1.5e-3（val400 mAP@0.50 0.1232）与
   低阈值 thr=0.05（val400 mAP@0.50 0.1764），均未超过旧 720/180×300 epochs 口径（val180 0.1579）。
3. 诊断：96×96 谱图 + stride 4 网格下 GT 框高度中位仅 3.6 px（p10=1 px），IoU@0.5 本质困难；
   检测器提升需要提高谱图分辨率 / 更强多信号分割基线，而非单纯堆数据或训练轮数。
4. `analyze_multi` 保持默认检测器路径 + 能量分割回退；当前生产建议仍为 `--no-detector`。

v0.2.6 变更（短驻留梳状证据救援，不改变模型特征口径）：
1. `features/comb.py::_scan_core(..., with_alt=True)` 在保持默认最优 lag 选择完全不变的前提下，
   额外输出 `alt`（k≥2 的多谐波最优候选）；`features/base.py` 把它写入诊断字段
   `comb_sig1_alt / comb_sig_alt / comb_k_alt / comb_kflat_alt / comb_L_alt / comb_scs_khz_alt`
   （不属于 `FEATURE_NAMES`，不进入模型向量，因此已训 `family_v1.pkl` 与训练数据无需改动）。
2. `decision/consistency.py::effective_sig1()`：当主候选只有单谐波（`comb_k<2`）且存在
   `comb_k_alt≥2`、`comb_kflat_alt≤0.35` 的备选时，守卫/类型校验/融合使用两者的较大 sig1；
   证据里记录 `comb_sig1_source=alt`。开发集仍有 8 条 −15/−10 dB Starlink 主候选为单谐波。
3. `io.py` 采样率键兼容 `fs`（Java-Starlink .mat）；`scripts/train.py` 增加真实策略口径的校准统计
   `unseen_hv_calib` / `unseen_unknown_calib`；新增 2 条单元测试（合计 43 条）。
4. 开发集结果与 v0.2.5 持平：118/120 = 98.3%、误报 1/300、未见 96/96。
5. Java-Starlink 短块明显改善：validation 34/103 → **46/103 = 44.7%**（+8 dB 22/22，0 dB 24/26），
   test 45/122 → **63/122 = 51.6%**（+8 dB 24/24，0 dB 39/44）；其中 12/18 个命中来自 `alt` 救援。
   剩余未命中（validation 0 dB 2/26、test 0 dB 5/44 及 −8/−16 dB 全部）备选 sig1 仅 4.0–6.4σ，
   属 1.333 ms 驻留的信息上限而非守卫阻挡。与 MenSAD 对比：validation 46 vs 45、test 63 vs 59，
   newsig 在 Java 跨生成器数据上首次略高于 MenSAD。
6. 曾试过把 `_scan_core` 全局改为优先 k≥2 并重建 `train_v4.npz` 重训：Java 0 dB 提升但
   dev 114/120、Java +8 dB 下滑，已回退并恢复 `train_v3.npz` 训练口径；当前只保留
   诊断字段 + 一致性救援方案。

v0.2.5 变更（域对齐 + 守卫软化，提交见 git log）：
1. `newsig/data/synth.py` 按 MenSAD 生成器口径重写：Starlink `fs=(125/187.5/240/250 MHz)`、
   `bw 100–255 MHz`、CP 比例 {0.07,0.125,0.25}、Wiener 相位噪声/CFO/±5 ppm 重采样；
   wifi 50 MHz/20–46 MHz、gsm 270833.33 baud/BT 0.3、tone/noise 88–108 MHz、
   qpsk_wide 256 MHz/101–120 MHz baud 等。重训 `artifacts/train_v3.npz` 后
   dev 高价值 110/120 → 118/120（starlink 32→40/40、entel 78/80），漏检只剩 2 条 0 dB entel
   （pred fm_voice / tone）。
2. `decision/consistency.py`：`comb_sig1<8σ` 由硬否决改为软降级（`SOFT_FAIL_PREFIXES`）——
   低 SNR 下 p_starlink≥0.98 的 8 条被救回，置信度 ×0.75、fusion 减权；b95/fc 硬约束不变。
3. dev 误报 1/300（v0.2.4 的 2 条中 ordinary_fm/0042 仍在，另 1 条被域对齐消除）。
4. Java-Starlink（validation/test）仍为 34/103、45/122，与 v0.2.4 相同：未命中不再是守卫阻挡，
   而是模型对 1.333 ms 短块的低 comb 样本判 `no_signal`（69/77 条）——短驻留域漂移仍未解决，
   且不得用 validation/test 调参。

v0.2.4 变更：Starlink 一致性守卫从多谐波平均 `comb_sig ≥ 8.0` 改为 CP 主峰单谐波
`comb_sig1 ≥ 8.0`（`newsig/decision/consistency.py` 的 `GUARDS["starlink"]`/`TYPE_RULES`）。
多谐波平均在短块/低 SNR 下会被稀释；改用主峰后开发集 starlink 25→29/40，Java 短块
不再被守卫全部误杀（见下）。

外部验证集结果（v0.2.6 重放，角色 validation/test，一次性口径——数据未参与调参）：
- Java-Starlink validation 103 块（1.333 ms，320000 点 @240 MHz，SNR −16/−8/0/+8 dB）：
  高价值命中 **46/103 = 44.7%**（+8 dB 22/22，0 dB 24/26，−8/−16 dB 0）；
  未命中 57 条为 `no_signal`（模型判 noise，comb_sig1/alt≈4.0–6.4）；
  报告 `reports/java_validation_v029.{json,md}`。
- Java-Starlink test 122 块：高价值命中 **63/122 = 51.6%**（+8 dB 24/24，0 dB 39/44，
  −8/−16 dB 0）；未命中 59 条 `no_signal`；报告 `reports/java_test_v029.{json,md}`。
- 与 MenSAD 对比（同数据）：validation 46 vs 45、test 63 vs 59，newsig 小幅反超；
  剩余差距主要是 −8/−16 dB 全无命中与 0 dB 少数 4.0–6.4σ 弱证据块，属 1.333 ms 驻留的
  可检测性边界（使用同驻留/更长驻留合成数据扩训或标定才可能继续提升，不得用 validation/test 调参）。

其他报告：
- 合成开集新种子评测 `reports/synthetic_eval.md`（seed=20261215，384 条）：高价值召回 61/64 = 0.9531，
  普通误报 3/224 = 0.0134（均 fm_voice），未见类拒识 96/96 = 1.0，证据不足 2，耗时 147.2 s。
- 特征组消融 `reports/ablation_v2.md`（full 准确率 0.9789 / 未见拒识 0.9333；去掉 comb 后未见拒识 0.6833）。
- 双路神经模型 `reports/dualpath_eval.md`（val 300：族准确率 0.9318，未知拒识 0.0278）。
- 学习式检测器 `reports/detector_v1.md` / `reports/detector_v1_test.md`（v0.2.8：192×96 谱图，1600/400/400
  数据，200 epochs 取 best_epoch 151：val400 mAP@0.50 **0.1598**、mAP@0.75 0.0063；独立 test400 **0.1557**
  / 0.0075；thr=0.05 时 val/test 0.2018 / 0.1991；旧 96×96 同数据 0.1296。平均预测框 4.64 / 真值 2.0；
  仍偏弱，多信号默认路径有赖能量分割兜底）。
- ONNX：`newsig/artifacts/dualpath_v1.onnx`（logits/embed/params 三段，torch 对齐最大差
  1.3e-6 / 8.9e-8 / 6.1e-5；产物被 .gitignore 忽略，可用命令重建）。

完整设计对照、接口、数据/训练流程与边界见 [docs/实施方案_v2.md](docs/实施方案_v2.md)；v1 历史记录见 [docs/实施方案_v1.md](docs/实施方案_v1.md)。

## 已实现模块

```
newsig/
  pipeline.py          analyze() / analyze_dwells()（多 look 累积）/ analyze_multi() 统一入口
  cli.py               统一 CLI：detect / multi / bench / eval / train / serve / app / aci / version
  serve.py             本机分析服务（交付工作台「自选数据」：目录浏览/系统文件夹选择/上传 → 实时推理 → 导出）
  app.py               桌面版交付工作台（pywebview 原生窗口 + 内嵌本机服务；--pickdir 子进程协议）
  io.py                .mat/.npz/.npy 读取（iq/data/x，fs_hz，fc_hz）
  taxonomy.py          族口径单一真源：族名/中文名/标签/高价值与未见集合/默认采样数
  config.py            仓库路径与默认超参数（NEWSIG_ARTIFACTS / NEWSIG_REPORTS / NEWSIG_MENSAD_DATA 可覆盖）
  utils.py             日志、随机种子、原子写 JSON、计时上下文
  data/synth.py        合成数据引擎（9 个已知族 + 3 个未见类，6 类物理损伤，带内 SNR）
  data/build.py        并行抽特征构建训练集 npz（--weighted 选 v2 梳状特征）
  data/repr.py         双路神经表征数据（谱图 + CP lag 剖面）
  data/detector_data.py 多信号检测（框标注）数据
  data/multisig.py     多信号混合
  data/augment.py      数据增广
  features/spectrum.py Welch PSD、b20/b95/b99、平坦度、熵、SNR 代理、占空比等 18 维
  features/hv9.py      hv9 口径 88 维特征（元信息/谱形/PSD/包络/时频跳频脉冲/梳状/调制 MOD 组）
  features/comb.py     梳状 CP 检测器（分段谱自相关 + MAD 稳健 z 分数 + 多 look/多谐波）
  features/spectrogram.py, lagprofile.py  双路神经输入
  features/base.py     39 维特征（18 谱 + 14 梳状 + 7 派生），版本化
  models/family.py     HistGradientBoosting 族分类器（9 类）
  models/conformal.py  按类 + SNR/时长分层的 Mondrian 分裂共形预测集 + q_floor
  models/ltt.py        LTT 统计保证（Hoeffding-Bentkus、未知阈值标定、分层认证）
  models/openset.py    开集四合一打分 + EVT 尾概率 + 组合打分器
  models/dualpath.py   谱图 CNN + CP-lag CNN 双路模型（ArcFace + 参数头）
  models/detector.py   CenterNet-lite 时频检测器（热图/宽高/偏移、focal+GIoU、NMS）
  models/novelty.py    新类发现（HDBSCAN 或贪心回退）/ 原型库 / 增量学习
  hv9/                 9 族高价值口径：rules.py（fc/fs 规格与类型校验）、analyzer.py（analyze_hv9 / HV9Analyzer / HV9Policy）、metrics.py（验收指标与报告）
  hv9/clean.py         实验版清洗数据增强口径 hv9_clean（缺 fc 波形路径 + 完整输入二次筛选 + 短片复核；默认口径仍 hv9）
  hv9/fusion.py        实验版九族融合筛选 hv9_fusion（完整 88 维 / 缺频 84 维两路 GBDT + 与 hv9_clean 先验融合与二次筛选；hv9_fusion.pkl 约 44 MB 本地不入库）
  hv9/sigmf.py         SigMF 录制读取器（meta 解析、cf32/ci16 读取、fc 回退、分片；mat/npz 回退）
  data/family_specs.json  9 族 + 5 普通类规格（fc/fs/带宽/参数范围；与数据生成要求一致）
  data/gen_hv9.py      9 族合成数据生成器（make_dataset 1.0 移植；20 ms；4 档 SNR；--fs-cap；--protocol-mod 协议仿真）
  decision/consistency.py  频段/带宽/SNR/CP 物理一致性（只降级 + 打分 + 概率融合）
  decision/policy.py   决策 v2：高价值 / 普通 / 未知 / 证据不足 / 不确定
  decision/audit.py    决策码统计、无法判定率、漂移 z 告警、审计 JSONL
  decision/online.py   在线 ACI（AdaptiveConformal / OnlineACI 持久化 / 覆盖判定 is_covered）
  detect/multi.py      能量滑窗多信号分割
  detect/tracker.py    Hungarian 航迹跟踪
  detect/stream.py     滑窗流式检测 + 多帧复核
  eval/metrics.py      指标与 Wilson CI、按 SNR/按类表
  eval/protocol.py     评测协议与角色
  eval/ablation.py     特征组消融
  eval/drift.py        漂移报告
  scripts/             train / eval_mensad / eval_external / eval_synthetic / eval_protocol / ablation / build_repr / build_hv9_features / train_hv9 /
                       eval_hv9_external / eval_real / calibrate_hv9 / eval_iq4_external / adapt_iq4_external / import_cleaning / train_cleaning / check_short / build_detector_data / train_detector / eval_detector / train_dualpath /                        eval_dualpath / analyze_one / bench / drift_weekly / mine_hardneg / export_onnx / train_fusion / field_samples /
                       build_delivery_page
tests/                 110 条单元测试（core / extended / neural / engineering / taxonomy / online / adversarial / hv9 / serve / app / realdata / cleaning / fusion / contract_audit / iq4_external / standard）
packaging/             PyInstaller 打包：newsig_workbench.spec、launch_app.py、make_icon.py、icon.ico
dist/                  桌面版产物：newsig交付工作台\newsig交付工作台.exe（整目录分发，可压缩 zip）
docs/                  交付结果页.html（数据驱动工作台，无预置评测数字）、实施方案_v1.md、实施方案_v2.md、真实数据复评与重标.md、hv9_improvement_plan.md、screening_gap_analysis.md（需求差距分析）、field_samples.csv（现场样本标注模板）、推送说明.md
启动交付工作台.bat      一键启动本机分析服务并打开交付工作台（等价 python -m newsig serve --open）
reports/               （历史评测留档；工作台不再读取）dev_v2、dev_v027、dev_v029、eval_dev、ablation_v2、dualpath_eval、
                       detector_v1、detector_v1_test、java_validation_v027、java_validation_v029、
                       java_test_v027、java_test_v029（json+md）                        cleaning_validation.json、cleaning_test.json、cleaning_noise.json、cleaning_results.md（清洗数据增强实验版评测）
                        fusion_test.json、fusion_validation.json、fusion_results.md（九族融合筛选实验版回归）
                        contract_screening_audit.md（验收核对，2026-12-25 增补）
                        iq4_external.{json,md}、iq4_adapt.{json,md}（v0.6.0 第四轮 IQ 外部评测与域自适应）
artifacts/             合成/训练集（train_v1/v2/v3）、family_v1.pkl、policy_v1/v2.json、openset_v1.npz、hv9_family.pkl、hv9_policy.json、
                       hv9_family_proto.pkl、hv9_policy_proto.json、hv9_policy_recal.json / hv9_temperature.json（重标 sidecar，可选）、hv9_clean.pkl（实验版，本地不入库）、hv9_fusion.pkl（融合实验版，约 44 MB，本地不入库）、
                       hv9_feats/、repr_v1.npz、detector_v1/v2/v3/v4.npz、dualpath_v1.pt、detector_v1.pt 等
                       （v0.4.1 起 core 4 产物入库：family_v1.pkl、openset_v1.npz、hv9_family.pkl、hv9_family_proto.pkl；其余仍按 README 重建）
```

## 明确边界

- 本实现是 v3.1 的**可执行工程版**：以 39 维可解释特征 + GBDT 为主力，神经网络路径
  （双路 CNN、CenterNet-lite）已具备数据—训练—评测—推理链路，但检测器精度仍弱（192×96 下 val400
  mAP@0.50 0.1598 / test400 0.1557，瓶颈为 stride 4 输出网格上窄带框仍只有 2–10 像素高），
  `analyze_multi` 在其输出不可用时回退能量分割。
- **9 族口径（v0.3.0）边界**：高价值 9 族识别率基于 `family_specs.json` 合成数据（5 个独立种子、含 fs 封顶样本），
  尚非真实录制数据；Link4A / Link22 在标准生成器中属同一 `narrow_digital` 波形（高带 fc 重叠、波特率范围相同、调制未区分），
  标准口径下族精确命中上限约 2/3 左右（见测试集族精确率）；Link11 与普通窄带数字在低 SNR 下仍偶有互判；
  `ds_preview` 96 条为小样本（每族 8 条），仅作快速核对，不代表认证结论。
- **协议仿真口径 `hv9_proto`（v0.4.0）边界**：Link4A=2FSK(h=1.0)、Link22=QPSK 是为验证高带 Link4A/Link22 可区分性而加的**仿真假设**，
  不是真实协议实现；真实 Link4A/Link22 波形仍需真实录制数据复评（`docs/真实数据复评与重标.md`）。
  标准口径 `hv9` 仍是默认口径，`hv9_proto` 为 opt-in；协议口径下高带 Link4A/Link22 可区分：测试 Link22 族精确 93.8%、型号正确率 99.4%；验证型号正确率 99.15%。
- **真实数据复评与重标（v0.4.0）边界**：工具链（SigMF/外部复评/无标签筛查/重标）已就绪并可用 `ds_preview` 跑通，
  但本机**无真实录制数据**——演示中的 Java-Starlink 1.333 ms 块是仿真波形；`calibrate_hv9 --apply` 只写 advisory sidecar
  （`hv9_policy_recal.json` / `hv9_temperature.json`），`HV9Analyzer` 仍只读 `hv9_policy.json`，启用重标需人工审阅后合并；
  重标仅覆盖 hv9 口径；`--role test` 拒绝调参；小样本（<30/类）触发护栏。
- **清洗数据增强口径 `hv9_clean`（v0.4.0 实验版）边界**：在 `D:\信号清洗` 清洗数据 + MenSAD/Java 外部数据上训练，缺 fc 走 84 维 ExtraTrees 波形路径、完整输入保留 `hv9` 判定 + 88 维二分类复核、短片加自相关门槛；原九族缺频测试误收仍为 7.5%（>1% 目标），低两档 SNR 命中略降，且 Java 测试集已参与阶段性检查（非盲测）——仿真回归**未过自动发布验收**（详见 `reports/cleaning_results.md`「尚未完成的发布条件」）；默认口径仍为 `hv9`，`hv9_clean` 为 opt-in；`hv9_clean.pkl` 约 40 MB 仅本地/实验构建，不入库。
- **九族融合筛选 `hv9_fusion`（v0.5.0 实验版）边界**：训练依赖本地 `hv9_clean.pkl`、`hv9_feats` 缓存与 `cleaning.npz`（`hv9_fusion.pkl` 约 44 MB 不入库）；九族缺频普通误收 10/160 = 6.25%（> 1% 目标），未见普通缺频待复核 17→39；Java 测试集参与阶段性检查（回归非盲测）；训练含 3017 条仿真/清洗样本；**现场样本用途/环境信息须逐段核实，禁止由文件名/用途直接推断或作为特征**；`docs/screening_gap_analysis.md` 所列 MemSAD/ObsNet 路线、动态门限与重构证据等未实现，不能宣称等效替代。默认口径仍 `hv9`/`hv9_proto`，`hv9_fusion` 为 opt-in 实验版。
- **第四轮 IQ 外部评测（v0.6.0）边界**：数据为 `hq-liu123/iq-cleaning-simulation` 第四轮仿真（Java 生成器，5 族、**无 fc**、块长 7.8–188.7 ms、批 1/2/3 独立批次）；跨生成器零样本六口径仅 63.37%–75.90%（官方 V2.0 99.60%）；域自适应（批 1+2 训练 → 批 3 盲测）96.70%/87.97%/99.86% 仍低于官方，−16 dB（55.56%）与 Link4A（67.24%）为短板，型号正确率 100% 含 fs→族信息泄漏（不构成真实可辨识度）；该口径为独立实验，不替代 9 族标准 `hv9`，也未接入页面/默认推理（工作台「自选数据」按整 MAT 作为一条信号，不做 25 块切分与 `labels` 对照）。数据与官方清洗工作台在 `data\iq4\`（不入库）。
- **CI 与仓库产物（v0.4.1）**：CI 在 ubuntu-latest（Python 3.11 / 3.12）运行全量测试；仅有 4 个核心口径产物（≈11.5 MB）入库，`hv9_clean.pkl`、检测器/双路数据、`hv9_feats/`、`/data/` 等大产物仍由本地按 README 重建（无 `hv9_clean.pkl` 时 `tests/test_cleaning.py` 自动跳过，无 `hv9_fusion.pkl` 时 `tests/test_fusion.py` 自动跳过，无 torch 时 `tests/test_neural.py` 自动跳过）。
- **模型产物与 scikit-learn 版本（v0.6.0）**：`newsig/artifacts/*.pkl*` 以 scikit-learn 1.9.1 训练并 pickle 序列化，`pyproject.toml` 约束 `scikit-learn>=1.3,<1.10`；实测 1.10.0 可直接运行大部分测试，但 `hv9_standard.pkl.gz` 反序列化会报 `TypeError`（`_BinMapper`/Tree Cython 结构变化），`load_standard()` 已改为给出可操作提示；升级 scikit-learn 需重跑 `train_standard.py` 等训练脚本重新导出产物并重跑 `reports/`。
- 已补齐：ONNX 导出与数值对齐、对抗/鲁棒性测试、在线 ACI 漂移闭环（`decision/online.py` +
  `pipeline` `aci/truth` 反馈 + `cli aci`）、未参与调参的 validation 评测入口与首跑。
- 尚未完成：真实录制数据与真实未知类开集评测（当前 Java-Starlink 也是仿真波形）、多站、
  短驻留（1.333 ms）场景的数据增广/门限独立标定、检测器继续扩训。
- 开发集已用于决策层参数调参，因此上述数字不能当作认证结论。
- 合成 → 实测域漂移仍是最大差距来源（保形阈值在小概率类上过紧、entel/voice 在 14 kHz
  附近重叠、1.333 ms 短驻留块的低 comb 被判 noise），对应 v3.1 §3 数据引擎与 §5.2 CP 检测器主线。
- `docs/实施方案_v2.md` §5 列出了完整的已知边界与未完成项；`reports/` 为最近一次评测输出。
