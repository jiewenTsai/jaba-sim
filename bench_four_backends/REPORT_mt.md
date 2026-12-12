# 四後端跨引擎完整基準報告（多執行緒）

- **日期**：2026-12-12 20:43:41 CST
- **系統**：Linux 7.0.0-34-generic｜CPU：12th Gen Intel(R) Core(TM) i5-12400（12 執行緒）｜RAM：62.6 GB
- **執行緒模式**：預設多執行緒（系統預設執行緒數）
- **R 版本**：R version 4.5.3 (2026-03-11)
- **套件版本**：`jaba.ir 0.1.2`, `lumos 0.4.2`, `jaba.torch 0.2.0`, `jaba 0.9.1`, `RTMB 2.0`, `TMB 1.9.25`, `torch 0.17.0`, `anvl 0.6.0.9000`, `pjrt 0.8.0.9005`, `stablehlo 0.7.0.9000`

### 後端說明
- `rtmb_tmb`：`jaba::jaba_ml(..., control = list(laplace_engine = "tmb"))`（標準 TMB 展開磁帶）
- `rtmb_louis`：`jaba::jaba_ml(..., control = list(laplace_engine = "louis"))`（結構化 Louis，專打 `quad + laplace`）
- `rtmb_anvl`：`jaba::jaba_ml(..., control = list(backend = "anvl"))`（XLA JIT：支援 `quad + laplace` Louis 與 `laplace + laplace` 二部圖 Schur 補數）
- `jaba_torch`：`jaba.torch::jaba_fit(..., method = "ml")`（純 `torch` + `lumos` 後端）

## 1. 隨機試題 Rasch IRT（`quadrature(7) + laplace()`，含 `log` 轉換）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `400 × 15` | `rtmb_tmb` | OK | 3.62 s | 415 MB | 3704.0939 | 基準 |
| `400 × 15` | `rtmb_louis` | OK | 3.51 s | 384 MB | 3704.0933 | 1.93e-05 |
| `400 × 15` | `rtmb_anvl` | OK | 4.24 s / 3.64 s | 644 MB | 3704.0933 | 1.93e-05 |
| `400 × 15` | `jaba_torch` | OK | 2.70 s | 700 MB | 3704.0938 | 2.61e-06 |
| `1000 × 20` | `rtmb_tmb` | OK | 11.51 s | 687 MB | 12092.7739 | 基準 |
| `1000 × 20` | `rtmb_louis` | OK | 9.70 s | 513 MB | 12092.7724 | 2.69e-05 |
| `1000 × 20` | `rtmb_anvl` | OK | 5.75 s / 4.28 s | 836 MB | 12092.7724 | 2.69e-05 |
| `1000 × 20` | `jaba_torch` | OK | 4.40 s | 1508 MB | 12092.7737 | 4.11e-05 |

## 2. 隨機試題 TPPCM（`quadrature(7) + laplace()`，多分類 2 維隨機試題）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `400 × 10` | `rtmb_tmb` | OK | 265.73 s | 2525 MB | 4019.1487 | 基準 |
| `400 × 10` | `rtmb_louis` | OK | 16.67 s | 1040 MB | 3775.9632 | 6.99e-01 |
| `400 × 10` | `rtmb_anvl` | OK | 12.45 s / 11.26 s | 972 MB | 3775.9632 | 6.99e-01 |
| `400 × 10` | `jaba_torch` | OK | 16.45 s | 1653 MB | 3775.9716 | 6.99e-01 |
| `1000 × 15` | `rtmb_tmb` | 逾時 (>1800s) | — | — | — | — |
| `1000 × 15` | `rtmb_louis` | OK | 77.34 s | 2740 MB | 14068.7904 | 基準 |
| `1000 × 15` | `rtmb_anvl` | OK | 22.95 s / 18.46 s | 1504 MB | 14068.7904 | 1.65e-06 |
| `1000 × 15` | `jaba_torch` | OK | 43.50 s | 5487 MB | 14068.7947 | 3.05e-05 |

## 3. 交叉隨機效果 IRT / CCREM（`laplace() + laplace()`）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `300 × 20` | `rtmb_tmb` | OK | 0.74 s | 283 MB | 3746.2483 | 基準 |
| `300 × 20` | `rtmb_louis` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `300 × 20` | `rtmb_anvl` | OK | 2.41 s / 1.69 s | 559 MB | 3746.2483 | 8.55e-08 |
| `300 × 20` | `jaba_torch` | OK | 2.49 s | 490 MB | 3746.2483 | 1.04e-05 |
| `1000 × 30` | `rtmb_tmb` | OK | 2.98 s | 337 MB | 18314.0545 | 基準 |
| `1000 × 30` | `rtmb_louis` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `1000 × 30` | `rtmb_anvl` | OK | 3.40 s / 1.75 s | 608 MB | 18314.0545 | 9.70e-13 |
| `1000 × 30` | `jaba_torch` | OK | 6.20 s | 839 MB | 18314.0545 | 4.70e-13 |

