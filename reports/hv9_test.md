# hv9 独立测试集（含 fs 封顶样本）

- 记录数：512（高价值 352 / 普通+噪声 160）
- 结论：**PASS**

## 验收指标

| 指标 | 实测 | 验收线 | 结果 |
| --- | --- | --- | --- |
| Pd@0/−5 dB | 100.0% | ≥ 95% | PASS |
| Pd@−10/−15 dB | 98.9% | ≥ 80% | PASS |
| 普通误收率 | 0.0% | ≤ 1% | PASS |
| 型号正确率 | 93.4% | ≥ 90% | PASS |
| 无法判定率 | 0.0% | ≤ 5% | PASS |

## 各高价值族 Pd / 型号正确率

| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 |
| --- | --- | --- | --- | --- | --- |
| link16 | Link 16 战术数据链 | 32 | 32/32 | 100.0% | 100.0% |
| havequick | HaveQuick 跳频电台 | 32 | 32/32 | 100.0% | 100.0% |
| link22 | Link 22 战术数据链 | 32 | 32/32 | 100.0% | 53.1% |
| link11 | Link 11 战术数据链 | 32 | 31/32 | 96.9% | 96.8% |
| link4a | Link 4A 战术数据链 | 32 | 31/32 | 96.9% | 77.4% |
| starlink | Starlink 卫星下行 | 64 | 64/64 | 100.0% | 100.0% |
| spy6 | SPY-6 舰载雷达 | 64 | 64/64 | 100.0% | 100.0% |
| spy1d | SPY-1D 舰载雷达 | 32 | 32/32 | 100.0% | 100.0% |
| entel_fm | Entel DX544 25 kHz FM | 32 | 32/32 | 100.0% | 100.0% |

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
| -15.0 dB | 88 | 86 | 97.7% |

## 漏检 / 族错样本（前 30）

- `link11/high_value/0102.mat` 真值 link11 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8608）
- `link11/high_value/0123.mat` 真值 link11 @ -15.0 dB → 判 link4a（hit=False, unknown_signal, conf=0.3577）
- `link22/high_value/0064.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9808）
- `link22/high_value/0065.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.882）
- `link22/high_value/0066.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8602）
- `link22/high_value/0067.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9815）
- `link22/high_value/0068.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.956）
- `link22/high_value/0071.mat` 真值 link22 @ 0.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7731）
- `link22/high_value/0076.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8959）
- `link22/high_value/0080.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8544）
- `link22/high_value/0082.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9735）
- `link22/high_value/0085.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8444）
- `link22/high_value/0086.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7125）
- `link22/high_value/0087.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.8393）
- `link22/high_value/0090.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.5806）
- `link22/high_value/0092.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.6192）
- `link22/high_value/0093.mat` 真值 link22 @ -15.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.7808）
- `link4a/high_value/0129.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.6879）
- `link4a/high_value/0137.mat` 真值 link4a @ -5.0 dB → 判 link22（hit=True, high_value_link22, conf=0.9105）
- `link4a/high_value/0145.mat` 真值 link4a @ -10.0 dB → 判 link22（hit=True, high_value_link22, conf=0.7705）
- `link4a/high_value/0153.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=True, high_value_link22, conf=0.8825）
- `link4a/high_value/0154.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=True, high_value_link22, conf=0.9764）
- `link4a/high_value/0155.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=False, unknown_signal, conf=0.55）
- `link4a/high_value/0157.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=True, high_value_link22, conf=0.7133）
- `link4a/high_value/0159.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=True, high_value_link22, conf=0.797）
