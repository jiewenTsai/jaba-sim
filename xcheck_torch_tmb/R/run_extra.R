# 對已存在的結果補 louis 與 anvl 兩欄（同一份資料、同一個模型），可續跑。
# 用法：Rscript R/run_extra.R <threads>
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a
nth <- as.integer(commandArgs(trailingOnly = TRUE)[1] %||% 2L)
suppressPackageStartupMessages(library(jaba))
source("R/models.R")
fs <- sort(list.files("results", "\\.rds$", full.names = TRUE))
fit_one <- function(m, dat, ctrl, warm = FALSE) {
  t0 <- proc.time()[[3]]
  f <- tryCatch(suppressWarnings(suppressMessages(jaba::jaba_ml(m, dat, control = ctrl))), error = function(e) e)
  sec <- proc.time()[[3]] - t0
  warm_sec <- NA_real_
  if (warm && !inherits(f, "error")) {
    t0 <- proc.time()[[3]]
    f2 <- tryCatch(suppressWarnings(suppressMessages(jaba::jaba_ml(m, dat, control = ctrl))), error = function(e) e)
    warm_sec <- proc.time()[[3]] - t0
  }
  ok <- !inherits(f, "error")
  list(ok = ok, err = if (!ok) conditionMessage(f) else "", nll = if (ok) -as.numeric(logLik(f)) else NA_real_,
    conv = if (ok) (f$convergence %||% f$opt$convergence %||% NA) else NA, par = if (ok) coef(f) else NULL,
    sec = sec, warm_sec = warm_sec)
}
for (f_out in fs) {
  res <- readRDS(f_out)
  if (!is.null(res$louis) && !is.null(res$anvl)) next
  dat <- xc_data(res$model, res$seed)
  m <- xc_model(res$model)
  res$louis <- fit_one(m, dat, list(laplace_engine = "louis"))
  res$anvl <- fit_one(m, dat, list(backend = "anvl"), warm = TRUE)
  for (nm in c("louis", "anvl")) {
    x <- res[[nm]]
    res[[nm]]$delta_vs_tmb <- x$nll - res$tmb_nll
    res[[nm]]$max_dpar_vs_tmb <- if (x$ok && length(x$par) == length(res$par_tmb)) max(abs(unname(x$par) - unname(res$par_tmb))) else NA_real_
  }
  saveRDS(res, f_out)
  cat(sprintf("%-9s r%03d  louis %s %+.2e %.1fs | anvl %s %+.2e %.1fs (warm %.1fs) %s\n", res$model, res$rep,
    res$louis$ok, res$louis$delta_vs_tmb, res$louis$sec, res$anvl$ok, res$anvl$delta_vs_tmb, res$anvl$sec,
    res$anvl$warm_sec, substr(paste(res$louis$err, res$anvl$err), 1, 80)))
}
