# hv9 训练集（拟合内）

- 记录数：2336（高价值 1536 / 普通+噪声 800）
- 结论：**PASS**

## 验收指标

| 指标 | 实测 | 验收线 | 结果 |
| --- | --- | --- | --- |
| Pd@0/−5 dB | 100.0% | ≥ 95% | PASS |
| Pd@−10/−15 dB | 100.0% | ≥ 80% | PASS |
| 普通误收率 | 0.0% | ≤ 1% | PASS |
| 型号正确率 | 94.5% | ≥ 90% | PASS |
| 无法判定率 | 0.0% | ≤ 5% | PASS |

- 可分辨型号正确率（剔除高带同波形 Link22 真值样本 84 条后）：100.0%（1452/1452）；Link4A/Link22 高带波形相同，按高带窄带数据链先验归并为 Link4A

## 各高价值族 Pd / 型号正确率

| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 | 可分辨型号 |
| --- | --- | --- | --- | --- | --- | --- |
| link16 | Link 16 战术数据链 | 160 | 160/160 | 100.0% | 100.0% | 100.0% |
| havequick | HaveQuick 跳频电台 | 160 | 160/160 | 100.0% | 100.0% | 100.0% |
| link22 | Link 22 战术数据链 | 160 | 160/160 | 100.0% | 47.5% | 100.0% |
| link11 | Link 11 战术数据链 | 160 | 160/160 | 100.0% | 100.0% | 100.0% |
| link4a | Link 4A 战术数据链 | 160 | 160/160 | 100.0% | 100.0% | 100.0% |
| starlink | Starlink 卫星下行 | 208 | 208/208 | 100.0% | 100.0% | 100.0% |
| spy6 | SPY-6 舰载雷达 | 208 | 208/208 | 100.0% | 100.0% | 100.0% |
| spy1d | SPY-1D 舰载雷达 | 160 | 160/160 | 100.0% | 100.0% | 100.0% |
| entel_fm | Entel DX544 25 kHz FM | 160 | 160/160 | 100.0% | 100.0% | 100.0% |

## 普通类误收

| 类 | 中文 | 样本 | 误收 | 误收率 | 误判去向 |
| --- | --- | --- | --- | --- | --- |
| ordinary_fm | 普通 FM 广播/对讲 | 160 | 0 | 0.0% | — |
| ordinary_digital | 普通窄带数字通信 | 160 | 0 | 0.0% | — |
| ordinary_noise | 纯噪声 | 160 | 0 | 0.0% | — |
| ordinary_tone | 单音/载波 | 160 | 0 | 0.0% | — |
| ordinary_ofdm | 普通宽带 OFDM（WiFi 类） | 160 | 0 | 0.0% | — |

## 按 SNR

| SNR | 样本 | 命中 | Pd |
| --- | --- | --- | --- |
| 0.0 dB | 384 | 384 | 100.0% |
| -5.0 dB | 384 | 384 | 100.0% |
| -10.0 dB | 384 | 384 | 100.0% |
| -15.0 dB | 384 | 384 | 100.0% |

## 漏检 / 族错样本（前 30）

- `link22/high_value/0320.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9997）
- `link22/high_value/0322.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0323.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0328.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0331.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0332.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0335.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9997）
- `link22/high_value/0336.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0337.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0339.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9996）
- `link22/high_value/0340.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0341.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0344.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0345.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0350.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0353.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0355.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0359.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9994）
- `link22/high_value/0362.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0366.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0368.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0369.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0370.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0371.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0372.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0374.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0375.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0376.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0378.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0379.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9995）
