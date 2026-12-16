# 9 族预览集 ds_preview（fs 封顶 100 MHz）

- 记录数：96（高价值 72 / 普通+噪声 24）
- 结论：**PASS**

## 验收指标

| 指标 | 实测 | 验收线 | 结果 |
| --- | --- | --- | --- |
| Pd@0/−5 dB | 100.0% | ≥ 95% | PASS |
| Pd@−10/−15 dB | 100.0% | ≥ 80% | PASS |
| 普通误收率 | 0.0% | ≤ 1% | PASS |
| 型号正确率 | 94.4% | ≥ 90% | PASS |
| 无法判定率 | 0.0% | ≤ 5% | PASS |

## 各高价值族 Pd / 型号正确率

| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 |
| --- | --- | --- | --- | --- | --- |
| link16 | Link 16 战术数据链 | 8 | 8/8 | 100.0% | 100.0% |
| havequick | HaveQuick 跳频电台 | 8 | 8/8 | 100.0% | 100.0% |
| link22 | Link 22 战术数据链 | 8 | 8/8 | 100.0% | 75.0% |
| link11 | Link 11 战术数据链 | 8 | 8/8 | 100.0% | 100.0% |
| link4a | Link 4A 战术数据链 | 8 | 8/8 | 100.0% | 75.0% |
| starlink | Starlink 卫星下行 | 8 | 8/8 | 100.0% | 100.0% |
| spy6 | SPY-6 舰载雷达 | 8 | 8/8 | 100.0% | 100.0% |
| spy1d | SPY-1D 舰载雷达 | 8 | 8/8 | 100.0% | 100.0% |
| entel_fm | Entel DX544 25 kHz FM | 8 | 8/8 | 100.0% | 100.0% |

## 普通类误收

| 类 | 中文 | 样本 | 误收 | 误收率 | 误判去向 |
| --- | --- | --- | --- | --- | --- |
| ordinary_fm | 普通 FM 广播/对讲 | 8 | 0 | 0.0% | — |
| ordinary_digital | 普通窄带数字通信 | 8 | 0 | 0.0% | — |
| ordinary_noise | 纯噪声 | 8 | 0 | 0.0% | — |

## 按 SNR

| SNR | 样本 | 命中 | Pd |
| --- | --- | --- | --- |
| 0.0 dB | 18 | 18 | 100.0% |
| -5.0 dB | 18 | 18 | 100.0% |
| -10.0 dB | 18 | 18 | 100.0% |
| -15.0 dB | 18 | 18 | 100.0% |

## 漏检 / 族错样本（前 30）

- `link22/high_value/0019.mat` 真值 link22 @ -5.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9938）
- `link22/high_value/0021.mat` 真值 link22 @ -10.0 dB → 判 link4a（hit=True, high_value_link4a, conf=0.9928）
- `link4a/high_value/0032.mat` 真值 link4a @ 0.0 dB → 判 link22（hit=True, high_value_link22, conf=0.7066）
- `link4a/high_value/0039.mat` 真值 link4a @ -15.0 dB → 判 link22（hit=True, high_value_link22, conf=0.979）
