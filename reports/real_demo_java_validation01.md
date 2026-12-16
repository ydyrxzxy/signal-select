# 真实录制疑似误收评测：validation-01

> **口径**：无真值实测录制 → 本报告只统计「疑似高价值 / 疑似误收」比例，**不是**真实误报率；录制默认视为非高价值/负样本，若录制中含真实高价值信号会被保守计入误收。
> **请求 profile**：`hv9`；**切片**：20 ms × 41 片（计划 41，失败 0）；**验收线**：max_fa_rate=1.00%；**生成时间**：2026-12-16T22:33:53+08:00
> **录制目录**：`D:\MenSAD\_data\real\validation-01`

## ⚠ 注意

- 41 片缺少中心频率（按 fc=None 评估）：规则不做频段否定，可能落到 unknown/evidence_insufficient，不应直接解读为带内误收（其中疑似高价值 41 片，详见 no_fc_stats）。
- 41 片为短切片（总时长不足 1 片或长录制尾部不足 1 片），特征可信度下降。
- 疑似误收率 100.00%（41/41）超过验收线 1.00%：请复查规则/阈值，或确认录制中是否含真实高价值信号（无真值，结论仅为疑似）。

## 总览

| 项 | 值 |
| --- | --- |
| 录制数（成功 / 失败 / 因预算跳过） | 41 / 0 / 0 |
| 切片数（计划 / 实际评估 / 读取或推理失败） | 41 / 41 / 0 |
| 切片长度 | 20 ms（短切片 41，整段兜底 41） |
| 疑似高价值（疑似误收）切片 | 41 |
| 疑似误收率（Wilson 95% CI） | 100.00% [91.43%, 100.00%] |
| 验收线 max_fa_rate | 1.00% |
| 结论 | **FAIL：疑似误收率超过验收线** |
| 无信号（no_signal） | 0 |
| 普通信号（ordinary） | 0 |
| 未知/拒判（unknown） | 0 |
| 证据不足（evidence_insufficient） | 0 |
| 无 fc 切片（实评 / 计划） | 41 / 41（其中疑似高价值 41） |
| profile 一致性 | 一致 |
| 执行方式 | 串行（workers=1） |

## 按录制

| 录制 | 格式 | 切片 | 疑似高价值 | 误收率 | no_signal | ordinary | unknown | evidence | 无 fc | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b004.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b007.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b010.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b016.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b018.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b022.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b025.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b027.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b030.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b005.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b007.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b011.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b015.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b017.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b023.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b025.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b002.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b004.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b006.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b009.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b011.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b013.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b016.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b019.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b021.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b023.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b025.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b027.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b030.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b003.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b005.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b009.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b011.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b014.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b016.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b018.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b020.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b024.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b027.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b030.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |
| Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b032.mat | mat | 1 | 1 | 100.00% | 0 | 0 | 0 | 0 | 1 | 总时长不足 1 片：按整段评估；1 片无 fc（按 fc=None 评估） |

## 误收明细（疑似高价值切片，前 30）

| # | t0 (s) | 录制 | 切片# | 判定族 | pred_class | confidence | reason | fc (MHz) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b004.mat | 0 | spy6 | spy6 | 0.937 | high_value_spy6 | — |
| 2 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b007.mat | 0 | spy6 | spy6 | 0.703 | high_value_spy6 | — |
| 3 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b010.mat | 0 | spy6 | spy6 | 0.906 | high_value_spy6 | — |
| 4 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b016.mat | 0 | spy6 | spy6 | 0.693 | high_value_spy6 | — |
| 5 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b018.mat | 0 | spy6 | spy6 | 0.669 | high_value_spy6 | — |
| 6 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b022.mat | 0 | spy6 | spy6 | 0.693 | high_value_spy6 | — |
| 7 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b025.mat | 0 | spy6 | spy6 | 0.911 | high_value_spy6 | — |
| 8 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b027.mat | 0 | spy6 | spy6 | 0.693 | high_value_spy6 | — |
| 9 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+0dB_b030.mat | 0 | spy6 | spy6 | 0.688 | high_value_spy6 | — |
| 10 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b005.mat | 0 | spy6 | spy6 | 0.674 | high_value_spy6 | — |
| 11 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b007.mat | 0 | spy6 | spy6 | 0.950 | high_value_spy6 | — |
| 12 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b011.mat | 0 | spy6 | spy6 | 0.673 | high_value_spy6 | — |
| 13 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b015.mat | 0 | spy6 | spy6 | 0.674 | high_value_spy6 | — |
| 14 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b017.mat | 0 | spy6 | spy6 | 0.951 | high_value_spy6 | — |
| 15 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b023.mat | 0 | spy6 | spy6 | 0.677 | high_value_spy6 | — |
| 16 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_+8dB_b025.mat | 0 | spy6 | spy6 | 0.950 | high_value_spy6 | — |
| 17 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b002.mat | 0 | spy6 | spy6 | 0.918 | high_value_spy6 | — |
| 18 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b004.mat | 0 | spy6 | spy6 | 0.687 | high_value_spy6 | — |
| 19 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b006.mat | 0 | spy6 | spy6 | 0.697 | high_value_spy6 | — |
| 20 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b009.mat | 0 | spy6 | spy6 | 0.879 | high_value_spy6 | — |
| 21 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b011.mat | 0 | spy6 | spy6 | 0.701 | high_value_spy6 | — |
| 22 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b013.mat | 0 | spy6 | spy6 | 0.697 | high_value_spy6 | — |
| 23 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b016.mat | 0 | spy6 | spy6 | 0.700 | high_value_spy6 | — |
| 24 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b019.mat | 0 | spy6 | spy6 | 0.656 | high_value_spy6 | — |
| 25 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b021.mat | 0 | spy6 | spy6 | 0.697 | high_value_spy6 | — |
| 26 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b023.mat | 0 | spy6 | spy6 | 0.913 | high_value_spy6 | — |
| 27 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b025.mat | 0 | spy6 | spy6 | 0.885 | high_value_spy6 | — |
| 28 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b027.mat | 0 | spy6 | spy6 | 0.888 | high_value_spy6 | — |
| 29 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-16dB_b030.mat | 0 | spy6 | spy6 | 0.909 | high_value_spy6 | — |
| 30 | 0.000 | Java-Starlink/validation/Starlink独立组/starlink/871430414_-8dB_b003.mat | 0 | spy6 | spy6 | 0.694 | high_value_spy6 | — |

（仅列前 30 条，共 41 条；完整列表见 JSON 的 `high_value_slices`。）

## 原因分布

| reason | 次数 | 占比 |
| --- | --- | --- |
| high_value_spy6 | 41 | 100.00% |

## 判定分布与被判族分布

| verdict | 含义 | 次数 | 占比 |
| --- | --- | --- | --- |
| high_value | 高价值（疑似误收） | 41 | 100.00% |
| evidence_insufficient | 证据不足 | 0 | 0.00% |
| no_signal | 无信号 | 0 | 0.00% |
| ordinary | 普通信号 | 0 | 0.00% |
| unknown | 未知/拒判 | 0 | 0.00% |

被判为高价值的族分布：

| 族 | 次数 | 占疑似高价值比例 |
| --- | --- | --- |
| spy6 | 41 | 100.00% |

## 口径与限制

- 无真值：实测录制默认视为“非高价值/负样本”，本报告只给「疑似高价值/疑似误收」比例，不是真实误报率；若录制中本就含真实高价值信号，会被保守地计入误收。
- 样本量：切片数较少时比例不稳定（见 Wilson 95% CI）；建议至少数百片，或要求 CI 上限不超过验收线后再下结论。
- 无 fc：录制缺少中心频率且未给 --fc-hz 时按 fc=None 评估，规则不做频段否定，可能落入 unknown/evidence_insufficient；此类切片单列（n_no_fc），不应直接当作带内误收解读。
- 短切片：总时长不足一片时按整段评估；长录制尾部不足一片时按尾片评估（均标注 short），特征可信度下降。
- 截断：切片总数受 --max-slices 限制，按录制顺序截断；未覆盖的录制/时段不计入本报告。
- profile：结论依赖 --profile；若请求 hv9_proto 而 pipeline 尚未分发该 profile（或模型/策略仍为 hv9），结果会不一致并在报告告警。
- 数据来源：仓库不内置真实录制；.npy 不携带 fs_hz，会被跳过并计入读取错误（请使用 SigMF 或携带 fs 的 .mat/.npz）。
- 执行方式：当前为单进程串行（--workers 仅校验并记录）；读取/推理失败的切片从分母剔除并在报告中列出。

## 结论

FAIL：疑似误收率 100.00%（41/41，95% CI [91.43%, 100.00%]）超过验收线 1.00%；无真值，结论为「疑似误收率超线」，需人工复核误收明细与录制内容。
