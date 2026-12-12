# 四後端跨引擎完整基準報告（單執行緒）

- **日期**：2026-12-12 18:19:43 CST
- **系統**：Linux 7.0.0-34-generic｜CPU：12th Gen Intel(R) Core(TM) i5-12400（12 執行緒）｜RAM：62.6 GB
- **執行緒模式**：單執行緒（OPENBLAS/OMP/MKL = 1）
- **R 版本**：R version 4.5.3 (2026-03-11)
- **套件版本**：`jaba.ir 0.1.2`, `lumos 0.4.2`, `jaba.torch 0.2.0`, `jaba 0.9.1`, `RTMB 2.0`, `TMB 1.9.25`, `torch 0.17.0`, `anvl 0.6.0.9000`, `pjrt 0.8.0.9005`, `stablehlo 0.7.0.9000`

### 後端說明
- `rtmb_tmb`：`jaba::jaba_ml(..., control = list(laplace_engine = "tmb"))`（標準 TMB 展開磁帶）
- `rtmb_louis`：`jaba::jaba_ml(..., control = list(laplace_engine = "louis"))`（結構化 Louis，專打 `quad + laplace`）
- `rtmb_anvl`：`jaba::jaba_ml(..., control = list(backend = "anvl"))`（Louis 核心換成 XLA JIT，專打 `quad + laplace`）
- `jaba_torch`：`jaba.torch::jaba_fit(..., method = "ml")`（純 `torch` + `lumos` 後端）

## 1. 隨機試題 Rasch IRT（`quadrature(7) + laplace()`，含 `log` 轉換）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `400 × 15` | `rtmb_tmb` | OK | 3.64 s | 412 MB | 3704.0939 | 基準 |
| `400 × 15` | `rtmb_louis` | OK | 2.96 s | 383 MB | 3704.0933 | 1.93e-05 |
| `400 × 15` | `rtmb_anvl` | OK | 4.22 s / 3.61 s | 643 MB | 3704.0933 | 1.93e-05 |
| `400 × 15` | `jaba_torch` | OK | 7.21 s | 804 MB | 3704.0938 | 2.61e-06 |
| `1000 × 20` | `rtmb_tmb` | OK | 10.88 s | 700 MB | 12092.7739 | 基準 |
| `1000 × 20` | `rtmb_louis` | OK | 9.23 s | 510 MB | 12092.7724 | 2.69e-05 |
| `1000 × 20` | `rtmb_anvl` | OK | 5.71 s / 4.34 s | 832 MB | 12092.7724 | 2.69e-05 |
| `1000 × 20` | `jaba_torch` | OK | 19.56 s | 1574 MB | 12092.7737 | 4.11e-05 |

## 2. 隨機試題 TPPCM（`quadrature(7) + laplace()`，多分類 2 維隨機試題）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `400 × 10` | `rtmb_tmb` | OK | 261.64 s | 2563 MB | 4019.1487 | 基準 |
| `400 × 10` | `rtmb_louis` | OK | 15.46 s | 1016 MB | 3775.9632 | 6.99e-01 |
| `400 × 10` | `rtmb_anvl` | OK | 11.41 s / 10.24 s | 932 MB | 3775.9632 | 6.99e-01 |
| `400 × 10` | `jaba_torch` | OK | 84.77 s | 2340 MB | 3775.9716 | 6.99e-01 |
| `1000 × 15` | `rtmb_tmb` | 逾時 (>1800s) | — | — | — | — |
| `1000 × 15` | `rtmb_louis` | OK | 74.84 s | 2714 MB | 14068.7904 | 基準 |
| `1000 × 15` | `rtmb_anvl` | OK | 20.36 s / 15.96 s | 1484 MB | 14068.7904 | 1.66e-06 |
| `1000 × 15` | `jaba_torch` | OK | 444.90 s | 9607 MB | 14068.7947 | 3.17e-05 |

## 3. 交叉隨機效果 IRT / CCREM（`laplace() + laplace()`）

| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |
|---|---|---|---:|---:|---:|---:|
| `300 × 20` | `rtmb_tmb` | OK | 0.59 s | 282 MB | 3746.2483 | 基準 |
| `300 × 20` | `rtmb_louis` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `300 × 20` | `rtmb_anvl` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `300 × 20` | `jaba_torch` | OK | 2.50 s | 488 MB | 3746.2483 | 1.06e-05 |
| `1000 × 30` | `rtmb_tmb` | OK | 2.45 s | 336 MB | 18314.0545 | 基準 |
| `1000 × 30` | `rtmb_louis` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `1000 × 30` | `rtmb_anvl` | 不適用（僅限 quad+laplace） | — | — | — | — |
| `1000 × 30` | `jaba_torch` | OK | 6.19 s | 837 MB | 18314.0545 | 4.70e-13 |

