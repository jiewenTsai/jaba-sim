# 用法：Rscript R/run.R <model|all> <reps> <threads>
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a
# 可續跑：每份 (模型, 資料) 一個 rds，已存在就跳過。jaba.torch 用工作樹（pkgload），jaba 用已安裝版。
args <- commandArgs(trailingOnly = TRUE)
ids <- if (length(args) < 1 || args[1] == "all") NULL else strsplit(args[1], ",")[[1]]
reps <- as.integer(if (length(args) >= 2) args[2] else 20L)
nth <- as.integer(if (length(args) >= 3) args[3] else 2L)
suppressMessages(pkgload::load_all("../../jaba.torch", quiet = TRUE))
suppressPackageStartupMessages(library(jaba))
source("R/models.R")
ids <- ids %||% xc_models
torch::torch_set_num_threads(nth)
dir.create("results", showWarnings = FALSE)
for (id in ids) for (r in seq_len(reps)) {
  f_out <- sprintf("results/%s_r%03d.rds", id, r)
  if (file.exists(f_out)) next
  seed <- 20261213L + 1000L * match(id, xc_models) + r
  dat <- xc_data(id, seed)
  m <- xc_model(id)
  t0 <- proc.time()[[3]]
  ft <- tryCatch(suppressWarnings(suppressMessages(jaba.torch::jaba_fit(m, dat, method = "ml", se = FALSE))),
    error = function(e) e)
  st <- proc.time()[[3]] - t0
  t0 <- proc.time()[[3]]
  fm <- tryCatch(suppressWarnings(suppressMessages(jaba::jaba_ml(m, dat, control = list(laplace_engine = "tmb")))),
    error = function(e) e)
  sm <- proc.time()[[3]] - t0
  ok_t <- !inherits(ft, "error")
  ok_m <- !inherits(fm, "error")
  nll_t <- if (ok_t) -as.numeric(logLik(ft)) else NA_real_
  nll_m <- if (ok_m) -as.numeric(logLik(fm)) else NA_real_
  par_t <- if (ok_t) coef(ft) else NULL
  par_m <- if (ok_m) coef(fm) else NULL
  max_dpar <- if (ok_t && ok_m && length(par_t) == length(par_m)) max(abs(unname(par_t) - unname(par_m))) else NA_real_
  res <- list(model = id, rep = r, seed = seed,
    torch_ok = ok_t, torch_err = if (!ok_t) conditionMessage(ft) else "", torch_nll = nll_t,
    torch_conv = if (ok_t) ft$convergence else NA, torch_backend = if (ok_t) ft$backend %||% NA else NA,
    torch_optimizer = if (ok_t) ft$optimizer %||% NA else NA, torch_sec = st,
    tmb_ok = ok_m, tmb_err = if (!ok_m) conditionMessage(fm) else "", tmb_nll = nll_m,
    tmb_conv = if (ok_m) (fm$convergence %||% fm$opt$convergence %||% NA) else NA, tmb_sec = sm,
    delta = nll_t - nll_m, max_dpar = max_dpar, par_torch = par_t, par_tmb = par_m, time = format(Sys.time()))
  saveRDS(res, f_out)
  cat(sprintf("%-9s r%03d  torch %s %-12s %.1fs | tmb %s %.1fs | delta %+.2e dpar %.1e\n", id, r, ok_t,
    res$torch_backend, st, ok_m, sm, res$delta, max_dpar))
}
