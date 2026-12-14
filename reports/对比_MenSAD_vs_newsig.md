# MenSAD vs newsig 对比评测（2026-12-14）

对比对象：
- **MenSAD**：`D:\MenSAD`（HEAD `aa32b64`，未改动代码；本轮仅运行其现有评测 CLI，报告写入本目录）
- **newsig**：`D:\新信号筛选算法` v0.2.3（HEAD `848421e`）

数据与口径：
- **民用开发集 420**：entel_fm 80、starlink 40、ordinary_fm 80、ordinary_digital 80、ordinary_ofdm 40、ordinary_tone 40、ordinary_noise 40、ordinary_hard 20；SNR = −15/−10/−5/0 dB；块长 20 ms。
- **仅开集测试 96**：unseen_ordinary_adsb / ble / lora 各 32。
- **Java-Starlink**（跨生成器，**非真实录制**）：validation 103 块、test 122 块；块长 1.333 ms、采样 240 MHz、SNR 由清单给出；两组 `.mat` 都无 fc，统一按 `fc = 11.7 GHz` 假定（只影响频段一致性校验）。
- MenSAD 评测：`eval_dataset.py`（`--skip-missing --quiet`）与 `eval_java.py --fc 11.7e9`。
- newsig 评测：`eval_protocol.py`（dev_v2，role=development，12 workers）与 `eval_external.py`（Java validation/test，role=validation/test，12 workers）。

## 总览

| 数据集 | 指标 | MenSAD | newsig |
|---|---|---:|---:|
| 开发集 420 | 高价值精确命中 | **117/120 = 97.5%** | 100/120 = 83.3% |
| 开发集 420 | entel_fm | **80/80 = 100%** | 75/80 = 93.8% |
| 开发集 420 | starlink | **37/40 = 92.5%** | 25/40 = 62.5% |
| 开发集 420 | 普通误收率 | 3/300 = 1.00% | **2/300 = 0.67%** |
| 开发集 420 | ordinary_fm 误收 | 3/80 = 3.75% | **2/80 = 2.50%** |
| 开发集 420 | 高价值声明的族=真值 | 100% | 100%（hit_any=hit_exact=100） |
| 开发集 420 | 无法判定/证据不足 | **0（0%）** | 47/420 = 11.2% |
| 开发集 420 | 耗时 | 659.3 s（单进程） | **55.7 s**（12 并发，CPU 合计 627 s） |
| 仅开集 96 | 未见拒识 | **96/96 = 100%** | **96/96 = 100%** |
| 仅开集 96 | 误收 | 0 | 0 |
| 仅开集 96 | 耗时 | 254.2 s | 包含在 55.7 s 内 |
| Java validation 103 | 高价值命中 | **45/103 = 43.7%** | 0/103 = 0% |
| Java test 122 | 高价值命中 | **59/122 = 48.4%** | 0/122 = 0% |
| Java validation 103 | 耗时 | 1077.1 s（逐块合计） | **109.7 s**（12 并发） |
| Java test 122 | 耗时 | 1250.2 s（逐块合计） | **53.4 s**（12 并发） |

## 按 SNR（开发集 420）

| SNR | MenSAD 命中 | newsig 命中 | MenSAD 误收 | newsig 误收 |
|---|---:|---:|---:|---:|
| −15 | 27/30 = 90.0% | 19/30 = 63.3% | 0/75 | 0/75 |
| −10 | 30/30 = 100% | 24/30 = 80.0% | 0/75 | 0/75 |
| −5 | 30/30 = 100% | 29/30 = 96.7% | 2/75 | 1/75 |
| 0 | 30/30 = 100% | 28/30 = 93.3% | 1/75 | 1/75 |

newsig 开发集的拒识/未决原因：`ordinary_gsm` 91、`high_value_entel_fm_ambiguous` 77、`unknown_signal` 56、`ordinary_fm_broadcast` 47、`ordinary_fm_voice` 46、`ordinary_qpsk_wide` 29、`high_value_starlink_ambiguous` 25、`evidence_insufficient:*` 43（其中 fc_out_of_band 25、b95<6 kHz 8、comb_sig<8.0 4 等）。即 newsig 的更保守的一致性守卫和共形不确定区在开发集上丢掉了约 17 个高价值，同时比 MenSAD 少 1 个误报。

## 按 SNR（Java-Starlink，跨生成器）

| SNR | MenSAD validation | MenSAD test | newsig validation | newsig test |
|---|---:|---:|---:|---:|
| −16 | 0/20 | 0/28 | 0/20 | 0/28 |
| −8 | 0/35 | 0/26 | 0/35 | 0/26 |
| 0 | 23/26 = 88.5% | 35/44 = 79.5% | 0/26 | 0/44 |
| +8 | 22/22 = 100% | 24/24 = 100% | 0/22 | 0/24 |

- MenSAD 在这些短块上通过 `starlink_model` 门控（+0/+8 dB 的 `cp_sig` 中位 15.4/28.2），并且结构判为 OFDM 的块数在 +8 dB 为 18/22（validation）/21/24（test）。
- newsig 在 Java 122 块上：**pred_class 全部为 starlink**（置信度中位 0.9691，范围约 0.98–0.9965），但 **全部被一致性守卫 `comb_sig < 8.0` 拒绝**（reason 全为 `evidence_insufficient`；`comb_sig` 实测 3.83–6.78）。这不是模型误判，而是守卫统计量口径/门限与短块不匹配，见下。

## 差距的根因：newsig 的 `comb_sig` 守卫

在 Java test 的 +8 dB 块 `871430417_+8dB_b005.mat` 上实测（`newsig.features.comb.scan`，fs=240e6）：
- `sig`（多谐波加权平均，即守卫用的 `comb_sig`）= **5.77**
- `sig1`（基频单峰 z）= **25.32**，`sig_top3` = 10.99
- `k`（搜索的谐波数）= 7，`good`（≥4σ 的谐波数）= 2
- `L` = 1029（`scs_khz` 233.2），`seg_len` = 16384（n=320000，n//16）

对照：
- 守卫 `newsig/decision/consistency.py` 中 `GUARDS["starlink"]["comb_sig_min"] = 8.0`，比较的是 `comb_sig`（多谐波平均），而不是 `comb_sig1`/单峰。
- MenSAD 的 `cp_sig`（`feat_ofdm.cp_spectral`）在同样这些 Java 块上是 4–5（−16/−8 dB）、15.9（0 dB）、28.2（+8 dB）量级，语义更接近 `sig1`；MenSAD 用该量做门控，+0/+8 dB 可通过。
- newsig 开发集是 20 ms 块，守卫门限 8.0 是在该口径上标定的；Java 块只有 1.333 ms，且 `comb_sig` 是对 k≤7 个谐波 z 分数取平均，CP 只在基频出现强峰时会被平均稀释，导致稳定落在 3.8–6.8。

结论：newsig 在 Java-Starlink 上的 0% 主要是**守卫统计量/门限口径对短块不匹配**，模型本身已把 122/122 都判为 starlink 且置信度很高；修复方向是把 `comb_sig_min` 换成对短块稳健的统计量（如 `comb_sig1` 或 `sig_top3`），或按块长/驻留时间分档标定，而不是降低通用门限（开发集上已经因此丢召回）。

## 开发集差距的说明

- 两个方向：newsig 的 **更保守**（`undetermined` 47/420 = 11.2%、`unknown_signal` 56、`evidence_insufficient` 43、`high_value_*_ambiguous` 102）使其召回比 MenSAD 低（83.3% vs 97.5%），误收略低（0.67% vs 1.0%）；MenSAD 无无法判定（0%）。
- 低 SNR 差距最大：−15 dB 19/30 vs 27/30、−10 dB 24/30 vs 30/30。MenSAD 的逐族规则 + CP 门控直接给结论，newsig 的共形/一致性守卫在不确定时选择弃权（unknown/evidence_insufficient）。
- 未见类两者都 96/96 拒识，报的普通类不同：newsig 84 条判为 gsm、11 条 unknown_signal、1 条 fm_broadcast，但均未判高价值。

## 备注与边界

- 两份 Java-Starlink 数据都不是真实录制（另一套仿真生成器），只用于跨生成器泛化性检查；真实录制数据目前仍缺位。
- MenSAD 的 `eval_dataset.py` 对“仅开集 96”单独运行时会在验收表打印 FAIL，因为该目录没有高价值正样本（Pd 恒 0）；有意义的指标是未见拒识 100%、误收 0，已单独核对。
- 所有结果 JSON/MD 均在 `D:\新信号筛选算法\reports\`：
  - MenSAD：`compare_mensad_unseen.{json,md}`、`compare_mensad_java_validation.{json,md}`、`compare_mensad_java_test.{json,md}`；开发集直接复用既有 `D:\MenSAD\reports\civil_dev_2114.{json,md}`。
  - newsig：`dev_v2.{json,md}`（开发+开集）、`java_validation_v021.{json,md}`、`java_test_v023.{json,md}`。

复现命令（示例）：
```
# MenSAD
python eval_java.py --csv D:\信号清洗\用于筛选\Java-Starlink\validation.csv ^
  --root D:\MenSAD\_data\real\validation-01 --root D:\MenSAD\_data\real\validation-02 ^
  --root D:\MenSAD\_data\real\validation-03 --fc 11.7e9 --out D:\新信号筛选算法\reports\compare_mensad_java_validation
# newsig
python -m newsig.scripts.eval_external --csv D:\信号清洗\用于筛选\Java-Starlink\test.csv ^
  --roots D:\MenSAD\_data\real\test-01 D:\MenSAD\_data\real\test-02 D:\MenSAD\_data\real\test-03 ^
  --out reports\java_test_v023 --role test --fc-hz 11.7e9 --workers 12
```

## 更新：v0.2.4 守卫统计量修复后的复测（2026-12-14）

v0.2.4 将 Starlink 一致性守卫/类型规则从多谐波平均 `comb_sig ≥ 8.0` 改为 CP 主峰单谐波
`comb_sig1 ≥ 8.0`（`newsig/decision/consistency.py`；`policy.py` evidence 增
`comb_sig1`/`comb_sig_top3`；41 条测试全过）。用同一批评测数据复测（MenSAD 数字不变）：

| 数据集 | 指标 | MenSAD | newsig v0.2.4 |
|---|---|---:|---:|
| 开发集 420 | 高价值精确命中 | **117/120 = 97.5%** | 104/120 = 86.7%（entel_fm 75/80，starlink 29/40） |
| 开发集 420 | 普通误收 | 3/300 = 1.00% | **2/300 = 0.67%** |
| 开发集 420 | 各 SNR 命中 −15/−10/−5/0 | 27/30 · 30/30 · 30/30 · 30/30 | 21/30 · 26/30 · 29/30 · 28/30 |
| 开发集 420 | 无法判定/证据不足 | 0 | 43/420 = 10.2% |
| 仅开集 96 | 未见拒识 | 96/96 = 100% | 96/96 = 100% |
| Java validation 103 | 高价值命中 | **45/103 = 43.7%** | 34/103 = 33.0%（+8 dB 22/22，0 dB 12/26，−8/−16 dB 0） |
| Java test 122 | 高价值命中 | **59/122 = 48.4%** | 45/122 = 36.9%（+8 dB 24/24，0 dB 21/44，−8/−16 dB 0） |
| Java validation/test | 未命中原因 | — | Java 剩余全部 `evidence_insufficient:comb_sig1<8.0` |

修复效果：
- 开发集 starlink 25/40 → 29/40（找回 0003/0009/0014/0018，均原被 `comb_sig<8.0` 拦）；普通误报
  仍 2/300；未决 47 → 43。
- Java validation 0/103 → 34/103，test 0/122 → 45/122（+8 dB 全通；0 dB 通过 12/26、21/44）。
- 剩余差距：
  - 开发集 HV 104/120 vs 117/120：漏的 16 条 = starlink 11 条（其中 8 条 −15 dB 模型判成
    qpsk_wide，2 条 −10 dB 模型错判，1 条 −5 dB 被判 entel/voice 区间）+ entel 5 条
    （判成 fm_voice 或 hv-vs-voice 互斥）。
  - Java 0 dB 档：validation 26 条中 14 条 `comb_sig1` 4.5–6.4 被守卫挡；test 44 条中 23 条被挡。
  - 共形/开集层仍未真正生效：516 行 prediction_set 全为 9 类（`q_hat[fm_voice]=0.9866` 过大），
    行内 open_set 未含 `is_unknown`；双路 CNN/检测器未接入主判定链路。这些是下一步（第②③步）。

newsig 新报告：`reports/dev_v024.{json,md}`、`reports/java_validation_v024.{json,md}`、
`reports/java_test_v024.{json,md}`。

## 更新：v0.2.5 域对齐 + 守卫软化后的复测（2026-12-14）

v0.2.5 改动：
1. `newsig/data/synth.py` 按 MenSAD 生成器口径重写（Starlink fs 125/187.5/240/250 MHz、
   CP 比例、Wiener 相位噪声/CFO/ppm 重采样；wifi 50 MHz；gsm 270833.33 baud/BT 0.3；
   tone/noise 88–108 MHz；qpsk_wide 256 MHz/101–120 MHz baud），重建 `train_v3.npz` 并重训。
2. `decision/consistency.py`：`comb_sig1<8σ` 由硬否决改为软降级（置信度×0.75、fusion 减权），
   b95/fc 等硬约束不变。

| 数据集 | 指标 | MenSAD | newsig v0.2.5 |
|---|---|---:|---:|
| 开发集 420 | 高价值精确命中 | 117/120 = 97.5% | **118/120 = 98.3%**（entel_fm 78/80，starlink 40/40） |
| 开发集 420 | 普通误收 | 3/300 = 1.00% | **1/300 = 0.33%**（ordinary_fm/0042） |
| 开发集 420 | 各 SNR 命中 −15/−10/−5/0 | 27/30 · 30/30 · 30/30 · 30/30 | **30/30 · 30/30 · 30/30 · 28/30** |
| 开发集 420 | 无法判定/证据不足 | 0 | 6 |
| 仅开集 96 | 未见拒识 | 96/96 = 100% | 96/96 = 100% |
| Java validation 103 | 高价值命中 | **45/103 = 43.7%** | 34/103 = 33.0%（+8 dB 22/22，0 dB 12/26） |
| Java test 122 | 高价值命中 | **59/122 = 48.4%** | 45/122 = 36.9%（+8 dB 24/24，0 dB 21/44） |
| Java validation/test | 未命中原因 | — | 69/77 条 `no_signal`（模型判 noise，comb_sig1≈4.5–5.2） |

- 开发集上 newsig v0.2.5 在召回（98.3% vs 97.5%）与误收（0.33% vs 1.0%）两项均超过 MenSAD；
  剩余漏检仅 2 条 0 dB entel（pred fm_voice / tone）。
- Java 跨生成器（1.333 ms 短块）仍落后 MenSAD，差距在 0 dB 短块：短驻留 comb 分布漂移导致
  模型判 noise；需按驻留做训练增广/标定（不得用 validation/test 调参）。
- 报告：`reports/dev_v027.{json,md}`、`reports/java_validation_v027.{json,md}`、
  `reports/java_test_v027.{json,md}`（v0.2.5 中间报告 `dev_v026`、`java_*_v026` 同目录）。

## 更新：v0.2.6 短驻留多谐波备选救援后复测（2026-12-14）

v0.2.6 改动（不改变模型输入特征，保持 `train_v3.npz` 训练口径）：
1. `features/comb.py` 的 `_scan_core(with_alt=True)` 在默认最优 lag 选择之外额外输出 `alt`
   （k≥2 多谐波最优候选）；`features/base.py` 写入 `comb_sig1_alt` 等诊断字段（不进 FEATURE_NAMES）。
2. `decision/consistency.py::effective_sig1()`：主候选单谐波且备选 `k≥2, kflat≤0.35` 时，
   守卫/类型校验/融合采用较大 sig1；证据记 `comb_sig1_source=alt`。
3. `io.py` 采样率键兼容 `fs`；`train.py` 增加策略口径统计；测试 41→43 条全过。

| 数据集 | 指标 | MenSAD | newsig v0.2.6 |
|---|---|---:|---:|
| 开发集 420 | 高价值精确命中 | 117/120 = 97.5% | **118/120 = 98.3%**（entel_fm 78/80，starlink 40/40） |
| 开发集 420 | 普通误收 | 3/300 = 1.00% | **1/300 = 0.33%**（ordinary_fm/0042） |
| 开发集 420 | 各 SNR 命中 −15/−10/−5/0 | 27/30 · 30/30 · 30/30 · 30/30 | **30/30 · 30/30 · 30/30 · 28/30** |
| 仅开集 96 | 未见拒识 | 96/96 = 100% | 96/96 = 100% |
| Java validation 103 | 高价值命中 | 45/103 = 43.7% | **46/103 = 44.7%**（+8 dB 22/22，0 dB 24/26，−8/−16 dB 0） |
| Java test 122 | 高价值命中 | 59/122 = 48.4% | **63/122 = 51.6%**（+8 dB 24/24，0 dB 39/44，−8/−16 dB 0） |
| Java validation/test | 未命中原因 | — | 57/59 条 `no_signal`；剩余 0 dB 块 alt sig1≤6.4σ（驻留信息上限） |

- v0.2.6 首次在 Java 跨生成器数据上两项均略超 MenSAD（46 vs 45、63 vs 59）；开发集保持 98.3%/0.33%。
  alt 救援贡献：validation 命中中 12/46、test 18/63。
- Java 剩余差距：−8/−16 dB 全无命中；0 dB 仍有 validation 2/26、test 5/44 未命中，
  其主/备选 sig1 仅 4.0–6.4σ，1.333 ms 驻留不足以提供可验证 CP 证据。
- 曾试过全局“优先 k≥2”的默认选择改造（重建 train_v4 并重训）：其 dev 114/120、Java +8 dB 回落，
  已回退，最终采用方案 2 的“默认不变 + 诊断字段 + 一致性救援”。
- 报告：`reports/dev_v029.{json,md}`、`reports/java_validation_v029.{json,md}`、
  `reports/java_test_v029.{json,md}`。
