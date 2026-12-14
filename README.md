# 新信号筛选算法（newsig v0.2）

按 `D:\MenSAD\docs\设计方案_v3.1_开集识别.md`（v3.1）落地的一套**独立、可运行**的开集高价值信号识别实现。
不修改 MenSAD 与信号清洗项目任何代码，只只读使用它们的评测数据。

## 快速开始

```powershell
$py = 'D:\MenSAD\.venv\Scripts\python.exe'   # Python 3.12 + numpy/scipy/scikit-learn（可选 torch）
cd 'D:\新信号筛选算法'

# 0) 统一 CLI（检测/多信号/基准/评测/训练/版本）
& $py -m newsig version
& $py -m newsig detect 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试\entel_fm\high_value\0001.mat'
& $py -m newsig multi  <某IQ文件> --thr 0.3            # 默认学习式检测器；加 --no-detector 用能量分割
& $py -m newsig bench  --n 4 --snr -5

# 1) 生成合成训练集（3560 条，9 类已知 + 3 类未见，4 档 SNR）
& $py -m newsig.data.build --out newsig\artifacts\train_v2.npz --workers 12

# 2) 训练族模型 + 分层共形校准 + 开集打分器 + 策略 v2（约 10 s）
& $py -m newsig.scripts.train --data newsig\artifacts\train_v2.npz --t-unknown 0.5 --q-floor 0.01

# 3) 在 MenSAD 民用物理层开发集 + 仅开集测试集上评测（516 条，约 55 s）
& $py -m newsig.scripts.eval_mensad `
  --dev-dir 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试' `
  --unseen-dir 'D:\MenSAD\_data\civil\MenSAD\数据\仅开集测试' `
  --out 'D:\新信号筛选算法\reports\eval_dev' --workers 12

# 4) 单文件推理（脚本入口）
& $py -m newsig.scripts.analyze_one 'D:\MenSAD\_data\civil\MenSAD\数据\开发与测试\entel_fm\high_value\0001.mat'

# 5) 单元测试（31 条）
& $py -m pytest tests -q
```

## 当前开发集结果（2026-12-14，516 条：420 开发 + 96 仅开集）

| 指标 | 结果 | Wilson 95% CI |
|---|---|---|
| 高价值召回（族精确命中） | 100/120 = **83.3%**（entel_fm 75/80，starlink 25/40） | [0.7565, 0.8894] |
| 普通信号误报率 | 2/300 = **0.67%** | [0.0018, 0.0240] |
| 未见类拒识率 | 96/96 = **100%** | [0.9615, 1.0] |
| 各 SNR 命中（−15/−10/−5/0 dB） | 19/30 · 24/30 · 29/30 · 28/30 | — |
| 证据不足/不确定 | 47 | — |
| 评测耗时 | 55.7 s（12 进程） | — |

> 这是**开发集数字**（设计 §11.1 允许用开发集调参），不是认证结论。
> 认证需使用未参与调参的 validation（Java-Starlink 103 块）、独立合成分层与真实录制数据。

其他报告：
- 特征组消融 `reports/ablation_v2.md`（full 准确率 0.9789 / 未见拒识 0.9333；去掉 comb 后未见拒识 0.6833）。
- 双路神经模型 `reports/dualpath_eval.md`（val 300：族准确率 0.9318，未知拒识 0.0278）。
- 学习式检测器 `reports/detector_v1.md`（val 60：mAP@0.50 0.0861，当前偏弱，多信号默认路径仍有赖能量分割兜底）。

完整设计对照、接口、数据/训练流程与边界见 [docs/实施方案_v2.md](docs/实施方案_v2.md)；v1 历史记录见 [docs/实施方案_v1.md](docs/实施方案_v1.md)。

## 已实现模块

```
newsig/
  pipeline.py          analyze() / analyze_dwells()（多 look 累积）/ analyze_multi() 统一入口
  cli.py               统一 CLI：detect / multi / bench / eval / train / version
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
  decision/consistency.py  频段/带宽/SNR/CP 物理一致性（只降级 + 打分 + 概率融合）
  decision/policy.py   决策 v2：高价值 / 普通 / 未知 / 证据不足 / 不确定
  decision/audit.py    决策码统计、无法判定率、漂移 z 告警、审计 JSONL
  detect/multi.py      能量滑窗多信号分割
  detect/tracker.py    Hungarian 航迹跟踪
  detect/stream.py     滑窗流式检测 + 多帧复核
  eval/metrics.py      指标与 Wilson CI、按 SNR/按类表
  eval/protocol.py     评测协议与角色
  eval/ablation.py     特征组消融
  eval/drift.py        漂移报告
  scripts/             train / eval_mensad / eval_protocol / ablation / build_repr /
                       build_detector_data / train_detector / eval_detector / train_dualpath /
                       eval_dualpath / analyze_one / bench / drift_weekly / mine_hardneg / export_onnx
tests/                 31 条单元测试（core / extended / neural / engineering / taxonomy）
docs/                  实施方案_v1.md、实施方案_v2.md
reports/               dev_v2、eval_dev、ablation_v2、dualpath_eval、detector_v1（json+md）
artifacts/             合成/训练集、family_v1.pkl、policy_v1/v2.json、openset_v1.npz、
                       repr_v1.npz、detector_v1.npz、dualpath_v1.pt、detector_v1.pt 等
```

## 明确边界

- 本实现是 v3.1 的**可执行工程版**：以 39 维可解释特征 + GBDT 为主力，神经网络路径
  （双路 CNN、CenterNet-lite）已具备数据—训练—评测—推理链路，但检测器精度仍弱（mAP 0.086），
  `analyze_multi` 在其输出不可用时回退能量分割。
- 尚未完成：ONNX 导出（当前 venv 缺 `onnx`/`onnxscript`）、CI 流水线、真实录制数据/多站、
  对抗样本、线上 ACI 漂移闭环。检测器与开集新类发现属研究性组件。
- 开发集已用于决策层参数调参，因此上述数字不能当作认证结论。
- 合成 → 实测域漂移仍是最大差距来源（保形阈值在小概率类上过紧、entel/voice 在 14 kHz
  附近重叠、−15 dB starlink 的 CP 信噪比不够），对应 v3.1 §3 数据引擎与 §5.2 CP 检测器主线。
- `docs/实施方案_v2.md` §5 列出了完整的已知边界与未完成项；`reports/` 为最近一次评测输出。
