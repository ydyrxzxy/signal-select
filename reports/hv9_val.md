# hv9 验证集（含 fs 封顶样本）

- 记录数：512（高价值 352 / 普通+噪声 160）
- 结论：**PASS**

## 验收指标

| 指标 | 实测 | 验收线 | 结果 |
| --- | --- | --- | --- |
| Pd@0/−5 dB | 100.0% | ≥ 95% | PASS |
| Pd@−10/−15 dB | 99.4% | ≥ 80% | PASS |
| 普通误收率 | 0.0% | ≤ 1% | PASS |
| 型号正确率 | 93.7% | ≥ 90% | PASS |
| 无法判定率 | 0.0% | ≤ 5% | PASS |

- 可分辨型号正确率（剔除高带同波形 Link22 真值样本 18 条后）：98.8%（329/333）；Link4A/Link22 高带波形相同，按高带窄带数据链先验归并为 Link4A

## 各高价值族 Pd / 型号正确率

| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 | 可分辨型号 |
| --- | --- | --- | --- | --- | --- | --- |
| link16 | Link 16 战术数据链 | 32 | 32/32 | 100.0% | 100.0% | 100.0% |
| havequick | HaveQuick 跳频电台 | 32 | 32/32 | 100.0% | 100.0% | 100.0% |
| link22 | Link 22 战术数据链 | 32 | 32/32 | 100.0% | 37.5% | 85.7% |
| link11 | Link 11 战术数据链 | 32 | 32/32 | 100.0% | 96.9% | 96.9% |
| link4a | Link 4A 战术数据链 | 32 | 32/32 | 100.0% | 96.9% | 96.9% |
| starlink | Starlink 卫星下行 | 64 | 64/64 | 100.0% | 100.0% | 100.0% |
| spy6 | SPY-6 舰载雷达 | 64 | 64/64 | 100.0% | 100.0% | 100.0% |
| spy1d | SPY-1D 舰载雷达 | 32 | 32/32 | 100.0% | 100.0% | 100.0% |
| entel_fm | Entel DX544 25 kHz FM | 32 | 31/32 | 96.9% | 100.0% | 100.0% |

## 普通类误收

| 类 | 中文 | 样本 | 误收 | 误收率 | 误判去向 |
| --- | --- | --- | --- | --- | --- |
| ordinary_fm | 普通 FM 广播/对讲 | 32 | 0 | 0.0% | — |
| ordinary_digital | 普通窄带数字通信 | 32 | 0 | 0.0% | — |
| ordinary_noise | 纯噪声 | 32 | 0 | 0.0% | — |
| ordinary_tone | 单音/载波 | 32 | 0 | 0.0% | — |
| ordinary_ofdm | 普通宽带 OFDM（WiFi 类） | 32 | 0 | 0.0% | — |

## 按 SNR

| SNR | 样本 | 命中 | Pd |
| --- | --- | --- | --- |
| 0.0 dB | 88 | 88 | 100.0% |
| -5.0 dB | 88 | 88 | 100.0% |
| -10.0 dB | 88 | 88 | 100.0% |
| -15.0 dB | 88 | 87 | 98.9% |

## 漏检 / 族错样本（前 30）

- `entel_fm/high_value/0283.mat` 真值 entel_fm @ -15.0 dB → 判 ordinary_noise（hit=False, no_signal, conf=0.9794）
- `link11/high_value/0120.mat` 真值 link11 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9973）
- `link22/high_value/0064.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9998）
- `link22/high_value/0065.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9997）
- `link22/high_value/0067.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=1.0）
- `link22/high_value/0068.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9968）
- `link22/high_value/0070.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9946）
- `link22/high_value/0074.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9993）
- `link22/high_value/0075.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9927）
- `link22/high_value/0077.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9995）
- `link22/high_value/0078.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9997）
- `link22/high_value/0080.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0081.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0082.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9996）
- `link22/high_value/0083.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9999）
- `link22/high_value/0084.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9997）
- `link22/high_value/0085.mat` 真值 link22 @ -10.0 dB → 判 link11（hit=True, high_value_link11, conf=0.9998）
- `link22/high_value/0086.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9992）
- `link22/high_value/0087.mat` 真值 link22 @ -10.0 dB → 判 link11（hit=True, high_value_link11, conf=0.9999）
- `link22/high_value/0088.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9976）
- `link22/high_value/0092.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9958）
- `link22/high_value/0093.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9921）
- `link4a/high_value/0137.mat` 真值 link4a @ -5.0 dB → 判 link11（hit=True, high_value_link11, conf=0.9834）
