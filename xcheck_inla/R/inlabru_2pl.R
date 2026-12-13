`%||%` <- function(a, b) if (is.null(a)) b else a
suppressMessages(pkgload::load_all("../../jaba.torch", quiet = TRUE))
suppressPackageStartupMessages({ library(INLA); library(inlabru) })
torch::torch_set_num_threads(2L)
set.seed(2026)
N <- 500L; J <- 10L
a <- seq(0.6, 2, length.out = J); b <- seq(-1.5, 1.5, length.out = J)
d <- expand.grid(p = seq_len(N), i = seq_len(J))
th <- rnorm(N)
d$y <- rbinom(nrow(d), 1, plogis(a[d$i] * th[d$p] - b[d$i]))
# jaba.torch ML
m <- jaba({
  la ~ normal(0, 1, dim = J)
  bb ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = N) |> laplace()
  y ~ bernoulli(logit = exp(la[i]) * theta[p] - bb[i])
})
t0 <- proc.time()[[3]]
ft <- suppressWarnings(jaba_fit(m, list(y = d$y, p = d$p, i = d$i, N = N, J = J), method = "ml"))
st <- proc.time()[[3]] - t0
a_t <- exp(ft$par[names(ft$par) == "la"])
cat(sprintf("jaba.torch ML: %.1fs backend %s conv %d\n", st, ft$backend, ft$convergence))
# inlabru：θ iid 精度固定 1；loga、b 用 iid 加大變異（近似固定效果）
cmp <- ~ theta(p, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE))) +
  loga(i, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE))) +
  bi(i, model = "iid", hyper = list(prec = list(initial = log(1 / 9), fixed = TRUE))) - 1
# 起點：預設（全 0）與資料導向（θ 取標準化總分）各跑一次
ss <- as.numeric(scale(tapply(d$y, d$p, sum)))
for (init in c("default", "sum_score")) {
cat("== inlabru start:", init, "\n")
opts <- list(bru_max_iter = 30, num.threads = "2:1", verbose = FALSE)
if (init == "sum_score") opts$bru_initial <- list(theta = ss, loga = rep(0, J), bi = rep(0, J))
t0 <- proc.time()[[3]]
fb <- tryCatch(bru(cmp, like(formula = y ~ exp(loga) * theta - bi, family = "binomial", data = d),
  options = opts), error = function(e) e)
sb <- proc.time()[[3]] - t0
if (inherits(fb, "error")) {
  cat("inlabru error:", conditionMessage(fb), "\n")
} else {
  it <- tryCatch(length(fb$bru_iter$iteration %||% unique(fb$bru_info$inlabru_version)), error = function(e) NA)
  it <- tryCatch(nrow(bru_convergence_plot(fb)$data), error = function(e) it)
  a_b <- exp(fb$summary.random$loga$mean)
  cat(sprintf("inlabru: %.1fs, iterations %s\n", sb, format(it)))
  print(round(rbind(true = a, torch = a_t, inlabru = a_b), 3))
  cat(sprintf("mean |a_inlabru - a_torch| = %.4f, mean |a_torch - a_true| = %.4f, mean |a_inlabru - a_true| = %.4f\n",
    mean(abs(a_b - a_t)), mean(abs(a_t - a)), mean(abs(a_b - a))))
}
}
