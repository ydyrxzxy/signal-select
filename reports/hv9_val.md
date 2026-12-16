# hv9 验证集（含 fs 封顶样本）

- 记录数：512（高价值 352 / 普通+噪声 160）
- 结论：**PASS**

## 验收指标

| 指标 | 实测 | 验收线 | 结果 |
| --- | --- | --- | --- |
| Pd@0/−5 dB | 97.2% | ≥ 95% | PASS |
| Pd@−10/−15 dB | 98.9% | ≥ 80% | PASS |
| 普通误收率 | 0.0% | ≤ 1% | PASS |
| 型号正确率 | 90.7% | ≥ 90% | PASS |
| 无法判定率 | 0.0% | ≤ 5% | PASS |

## 各高价值族 Pd / 型号正确率

| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 |
| --- | --- | --- | --- | --- | --- |
| link16 | Link 16 战术数据链 | 32 | 32/32 | 100.0% | 100.0% |
| havequick | HaveQuick 跳频电台 | 32 | 32/32 | 100.0% | 100.0% |
| link22 | Link 22 战术数据链 | 32 | 30/32 | 93.8% | 50.0% |
| link11 | Link 11 战术数据链 | 32 | 30/32 | 93.8% | 93.3% |
| link4a | Link 4A 战术数据链 | 32 | 30/32 | 93.8% | 50.0% |
| starlink | Starlink 卫星下行 | 64 | 64/64 | 100.0% | 100.0% |
| spy6 | SPY-6 舰载雷达 | 64 | 64/64 | 100.0% | 100.0% |
| spy1d | SPY-1D 舰载雷达 | 32 | 32/32 | 100.0% | 100.0% |
| entel_fm | Entel DX544 25 kHz FM | 32 | 31/32 | 96.9% | 100.0% |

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
| 0.0 dB | 88 | 87 | 98.9% |
| -5.0 dB | 88 | 84 | 95.5% |
| -10.0 dB | 88 | 88 | 100.0% |
| -15.0 dB | 88 | 86 | 97.7% |

## 漏检 / 族错样本（前 30）

- `entel_fm/high_value/0283.mat` 真值 entel_fm @ -15.0 dB → 判 ordinary_noise（hit=False, no_signal, conf=0.9991）
- `link11/high_value/0096.mat` 真值 link11 @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.6438）
- `link11/high_value/0100.mat` 真值 link11 @ 0.0 dB → 判 link4a（hit=False, unknown_signal, conf=0.4482）
- `link11/high_value/0106.mat` 真值 link11 @ -5.0 dB → 判 link4a（hit=False, unknown_signal, conf=0.4529）
- `link11/high_value/0120.mat` 真值 link11 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9831）
- `link22/high_value/0065.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8831）
- `link22/high_value/0067.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9908）
- `link22/high_value/0068.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9892）
- `link22/high_value/0070.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.6651）
- `link22/high_value/0074.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=False, unknown_signal, conf=0.5267）
- `link22/high_value/0075.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7698）
- `link22/high_value/0077.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.736）
- `link22/high_value/0078.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8445）
- `link22/high_value/0080.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9929）
- `link22/high_value/0081.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.773）
- `link22/high_value/0082.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7347）
- `link22/high_value/0083.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7005）
- `link22/high_value/0085.mat` 真值 link22 @ -10.0 dB → 判 link11（hit=True, high_value_link11, conf=0.9915）
- `link22/high_value/0087.mat` 真值 link22 @ -10.0 dB → 判 link11（hit=True, high_value_link11, conf=0.9988）
- `link22/high_value/0088.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8654）
- `link22/high_value/0092.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=False, unknown_signal, conf=0.4823）
- `link22/high_value/0093.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8194）
- `link4a/high_value/0131.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.9523）
- `link4a/high_value/0132.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.5992）
- `link4a/high_value/0133.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.6439）
- `link4a/high_value/0134.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.8757）
- `link4a/high_value/0136.mat` 真值 link4a @ -5.0 dB → 判 link22（hit=False, unknown_signal, conf=0.5004）
- `link4a/high_value/0137.mat` 真值 link4a @ -5.0 dB → 判 link11（hit=False, unknown_signal, conf=0.5175）
- `link4a/high_value/0140.mat` 真值 link4a @ -5.0 dB → 判 link22（hit=True, high_value_link22, conf=0.9583）
- `link4a/high_value/0143.mat` 真值 link4a @ -5.0 dB → 判 link22（hit=True, high_value_link22, conf=0.7966）
