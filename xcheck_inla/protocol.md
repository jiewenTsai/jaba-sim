# INLA 對照（xcheck_inla）

建立：2026-12-13。預測在跑之前寫下，之後只附加。版本：INLA 26.8.7、inlabru 2.15.0。

## A. 線性預測子模型：INLA 當比較對象（R/ri_logit.R）

二元隨機截距，150 組 × 4 個觀察，先驗相同（s ~ half_normal(2)、b0 ~ normal(0, 2)）。
參考答案：jaba.torch 的 25 點 AGHQ（每組一維，可以算到接近精確）。比較 INLA 預設、jaba.torch ELGM（Laplace）、
ELGM 加 IS 修正（control$laplace_is = 1000）。

第一份資料的先導結果（看過才寫 B 的預測，A 本身沒有事先寫預測，屬探索性）：
INLA 的 s 後驗平均 1.0313，Laplace 1.0350，IS 1.1406，AGHQ25 1.1355。
INLA 的 VB 修正開或關，s 都是 1.0313，只有 b0 從 0.3296 變成 0.3661（AGHQ25 0.3783）。

## B. 雙線性模型：inlabru 實測（R/inlabru_2pl.R）

2PL：N 500 人 × 10 題，完整設計，a_i 介於 0.6 到 2，θ ~ N(0, 1)。inlabru 用 `b + exp(loga) * theta` 迭代線性化。
參考：jaba.torch 的 ML（θ 用 Laplace）。

預測（跑之前）：
- B1：inlabru 收斂（bru 回報的線性化迭代在預設上限內停下）。
- B2：題目斜率估計和 jaba.torch 的差，平均絕對差 < 0.1。
- B3：inlabru 比 jaba.torch 慢。

門檻：B1 或 B2 不成立，就在論文裡寫「inlabru 在這個模型上不可靠」並附數字。成立的話，要改寫成「inlabru 能跑但較慢」，
不能說它跑不動。

## 結果（2026-12-13）

### A. 二元隨機截距，10 份資料（results/ri_logit.csv）

對 AGHQ25 的平均絕對誤差：

| 方法 | s 後驗平均 | log p(y) | b0 後驗平均 | 平均秒數 |
|---|---|---|---|---|
| jaba.torch ELGM（Laplace） | 0.1159 | 3.0487 | 0.0029 | 1.11 |
| jaba.torch ELGM + IS（S = 1000） | 0.0034 | 0.0317 | 0.0004 | 3.67 |
| INLA 26.8.7 預設 | 0.1176 | 2.7372 | 0.0093 | 0.32 |

AGHQ25 平均：s 1.4814、log p(y) −389.3354。INLA 和我們的 Laplace 有同樣的變異成分偏誤（s 低估約 0.12）。
INLA 的 VB 修正只修潛在場平均（b0），不修超參數。這個模型 INLA 最快。

### B. inlabru 2PL（results_inlabru_2pl.txt）

| 起點 | 斜率估計 | 對 jaba.torch 平均絕對差 | 對真值平均絕對差 | 秒數 |
|---|---|---|---|---|
| 預設（全 0） | 9 題卡在 1.011 到 1.019，1 題 2.001 | 0.4224 | 0.3440 | 14.3 |
| 標準化總分 | 6.1 到 31.0（第一次執行是 1.09 到 1.53，兩次不同） | 16.2692 | 16.3635 | 14.1 |

jaba.torch ML 對真值平均絕對差 0.1897，5.0 秒（走一般 Laplace，見下）。INLA 多次警告 vb.correction 中止與 logl 出現 NAN/INF。

判定：B1 無法判斷（沒有取到迭代紀錄），B2 不成立，B3 成立。依門檻，論文可以寫 inlabru 在 2PL 上不可靠，附這張表。
預設起點卡住的原因（推論）：在 θ = 0 線性化時，exp(loga)·θ 對 loga 的導數是 0，斜率不會動。

### 附帶發現

jaba.torch 的 2PL（`exp(la[i]) * theta[p]`）沒有走快速路徑：塊對角路徑報「the linear predictor is not of the template form」。
這是 perf/outer-optimizer 新加的退回通知第一次抓到的問題。2PL 是核心模型，要另外處理。
補充（同日核對）：改寫成 `a ~ lognormal(0, 1, dim = J)` 與 `a[i] * theta[p]` 就走快速路徑（torch_elgm，2.6 秒，估計值和一般路徑相同）。
所以缺口只在「線性預測子裡寫 exp()」這種寫法，不是 2PL 本身。可以在文件裡建議用 lognormal 寫斜率，或讓模板接受 exp(φ) 係數。
