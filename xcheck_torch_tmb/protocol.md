# torch 對 TMB 數值對照組（xcheck_torch_tmb）

建立：2026-12-13。預測與門檻在跑之前寫下，之後只附加，不改寫。

## 目的

同一份資料、同一個模型，jaba.torch 的 ML（`jaba_fit(method = "ml")`）和 jaba 的 TMB 後端
（`jaba::jaba_ml(control = list(laplace_engine = "tmb"))`）應該得到同一個最大概似值。
兩邊都說收斂卻不一致時，表示有一邊有錯。2026-12-13 的 Schur 切點錯誤（GRM 默默退回慢路徑）就是這類問題，
這組對照要讓它下次被自動抓到。

## 模型清單（每個 20 份資料）

| 代號 | 模型 | 結構 | 預期的 torch 後端 |
|---|---|---|---|
| lmm | 常態隨機截距，40 組 × 5 | 塊對角 | torch_elgm |
| ri_logit | 二元隨機截距，150 組 × 4 | 塊對角 | torch_elgm |
| ccrem1pl | 二元交叉，P 200 × I 20，全部配對 | 二部圖 | torch_schur |
| grm_cross | Huang & Cai 型 GRM 交叉，J 200、K 20、10% 配對、10 題 5 類 | 二部圖 | torch_schur |
| ri_rasch | 題目隨機效果 Laplace，能力 7 點求積，N 300 × J 15 | 混合 | 其他 |

## 衡量

- Δ = torch 的 −logLik 減 TMB 的 −logLik
- 參數最大絕對差
- 兩邊的收斂碼、torch 實際用的後端與最佳化器、時間

## 預測（跑之前）

- X1：兩邊都收斂時，|Δ| < 1e-6，所有模型。
- X2：torch 的後端和上表一致（不會默默退回一般 Laplace）。
- X3：TMB 不收斂或報錯的比例在每個模型都不超過 5%。

## 門檻

- 任何一份資料兩邊都收斂但 |Δ| > 1e-4：當成錯誤，先查，不寫進任何效能比較。
- X2 不成立：快速路徑有問題，先查。

## 結果（2026-12-13，jaba.torch 分支 perf/outer-optimizer 工作樹、jaba 0.9.1、2 執行緒）

| 模型 | 份數 | 兩邊都收斂 | TMB 失敗 | torch 後端 | 最大 \|Δ\| | 參數最大差 | torch 秒數中位數 | TMB 秒數中位數 |
|---|---|---|---|---|---|---|---|---|
| lmm | 20 | 20 | 0 | torch_elgm | 3.46e-11 | 2.90e-07 | 0.458 | 0.028 |
| ri_logit | 20 | 20 | 0 | torch_elgm | 2.86e-08 | 1.05e-05 | 0.301 | 0.035 |
| ccrem1pl | 20 | 20 | 0 | torch_schur | 2.64e-08 | 2.68e-05 | 1.752 | 0.493 |
| grm_cross | 20 | 20 | 0 | torch_schur | 2.29e-07 | 1.45e-04 | 17.560 | 3.803 |
| ri_rasch | 20 | 20 | 0 | torch_laplace_quad | 9.73e-05 | 2.29e-05 | 2.466 | 3.417 |

判定：
- X1：四個純 Laplace 模型成立。ri_rasch 不成立：Δ 中位數 −8.07e-05，每份都是 torch 的 −logLik 較低，參數差只有 2e-5。
  這是兩邊 7 點求積的近似不同（推論：中心或尺度的取法不同），不是最佳化沒到。沒有超過 1e-4 的錯誤門檻，但要查清楚哪一邊的求積比較準。
- X2：成立，五個模型都走預期的後端，沒有默默退回。
- X3：成立，TMB 100 份全部收斂。

速度（附帶，不是這組的目的）：TMB 在四個純 Laplace 模型都比較快，grm_cross 是 3.8 秒對 17.6 秒。只有 ri_rasch torch 較快。
這和「torch 為主力」的定位不衝突（穩定性與功能），但論文不能說 torch 在這些模型上比 TMB 快。

資料產生器修正一次：grm_cross 原本用隨機切點，第 1 份資料有空的類別，cut[1,1] 跑到無限遠（torch 38.7、TMB 20.3，−logLik 相同）。
改成固定間距切點後重跑。這不是引擎錯誤。

## 補充：louis 與 anvl（2026-12-13，使用者要求加入）

同 100 份資料，`jaba::jaba_ml(control = list(laplace_engine = "louis"))` 與 `control = list(backend = "anvl")`，對 TMB 比。anvl 另記第二次（暖機後）時間。

| 模型 | 引擎 | 收斂 | 不支援 | 最大 \|Δ vs TMB\| | Δ 中位數 | 秒數中位數 | anvl 暖機後 |
|---|---|---|---|---|---|---|---|
| lmm | louis | 20 | 0 | 0 | 0 | 0.028 | |
| ri_logit | louis | 20 | 0 | 0 | 0 | 0.034 | |
| ccrem1pl | louis | 20 | 0 | 0 | 0 | 0.467 | |
| grm_cross | louis | 20 | 0 | 0 | 0 | 3.699 | |
| ri_rasch | louis | 20 | 0 | 5.85e-04 | −3.54e-04 | 3.365 | |
| lmm | anvl | 0 | 20 | | | 0.017 | |
| ri_logit | anvl | 0 | 20 | | | 0.019 | |
| ccrem1pl | anvl | 20 | 0 | 3.73e-09 | −4.09e-12 | 2.232 | 2.17 |
| grm_cross | anvl | 0 | 20 | | | 0.308 | |
| ri_rasch | anvl | 20 | 0 | 5.85e-04 | −3.54e-04 | 4.490 | 4.48 |

anvl 不支援的原因（錯誤訊息）：lmm、ri_logit 只有一個隨機區塊（anvl 的純 Laplace Schur 要兩個）；grm_cross 用 dordlogit_cols。

判讀：
- louis 在四個純 Laplace 模型和 TMB 完全相同（Δ = 0）。推論：louis 在沒有 quadrature() 時直接用 TMB 的 Laplace，所以這四個模型上它不是獨立的對照。
- ri_rasch 有三個不同的值：louis 和 anvl 彼此一致（差 < 1e-12），比 TMB 低約 3.5e-4。torch 比 TMB 低約 8e-5，比 louis 高 1.45e-4 到 5.26e-4。
  三者都說收斂，參數差 < 7e-5。差別來自混合求積與 Laplace 的近似方式，不是最佳化。要知道哪個比較準，需要提高求積點數做參考答案。
  外來分析說「三引擎一致」，在這組資料上只到 1e-4 的量級。
- anvl 暖機後時間和第一次差不多（ccrem1pl 2.17 對 2.23 秒），所以這裡的時間不是 JIT 編譯主導。
