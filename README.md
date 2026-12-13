# jaba-sim

`jaba` 生態系（[`jaba.ir`](https://github.com/jiewenTsai/jaba.ir) / [`lumos`](https://github.com/jiewenTsai/lumos) / [`jaba.torch`](https://github.com/jiewenTsai/jaba.torch) / `jaba`）的跨後端效能基準與 Monte Carlo 模擬實驗倉庫。

---

## 實驗目錄

| 資料夾 | 主題 | 說明 |
|---|---|---|
| [`bench_four_backends/`](bench_four_backends/) | **四後端跨引擎基準（Linux / macOS）** | 同一份 `jaba.ir::jaba_model()` 語法對照 `rtmb_tmb`、`rtmb_louis`、`rtmb_anvl`（XLA）、`jaba_torch`（含 4 後端 × 6 情境、多執行緒與單執行緒模式、峰值 RSS、GitHub 一鍵安裝腳本） |
| [`sim_ccrem_irt/`](sim_ccrem_irt/) | **CCREM 交叉隨機效果 IRT 模擬研究（v1-full）** | ADEMP 計畫書、SimDesign 24 條件 × 500 重複腳本與凍結報表（對照 `torch_map`、`torch_elgm`、`rtmb_map`、`tmbstan_hmc`） |
| [`xcheck_torch_tmb/`](xcheck_torch_tmb/) | **跨引擎數值對照（torch / TMB / louis / anvl）** | 5 個模型 × 20 份資料，同一份資料比 −logLik 與參數；預測與門檻寫在 protocol.md |
| [`xcheck_inla/`](xcheck_inla/) | **INLA 與 inlabru 對照** | 二元隨機截距對 25 點 AGHQ 參考答案（Laplace、IS 修正、INLA）；inlabru 2PL 實測 |

---

## Linux 伺服器快速開始（跑四後端基準）

```bash
git clone https://github.com/jiewenTsai/jaba-sim.git
cd jaba-sim/bench_four_backends

# 1. 安裝系統前置（Ubuntu / Debian；RHEL 請見 bench_four_backends/README.md）
sudo apt-get update && sudo apt-get install -y build-essential g++ libprotobuf-dev protobuf-compiler time

# 2. 從 GitHub 抓取最新版 jaba.ir / lumos / jaba.torch / jaba 與 anvl/pjrt
export GITHUB_PAT="ghp_你的GitHubToken"   # jaba 為私人倉庫需要 PAT
Rscript setup_packages.R

# 3. 執行多執行緒 + 單執行緒完整 4x6 基準（自動輸出 REPORT_mt.md / REPORT_st.md）
nohup Rscript run_bench.R --mode=both > bench_linux.log 2>&1 &
tail -f bench_linux.log
```
