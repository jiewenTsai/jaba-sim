# INLA 對 jaba.torch ELGM：二元隨機截距（線性預測子，INLA 能直接跑）。參考答案：jaba.torch 25 點 AGHQ。
`%||%` <- function(a, b) if (is.null(a)) b else a
suppressMessages(pkgload::load_all("../../jaba.torch", quiet = TRUE))
suppressPackageStartupMessages(library(INLA))
torch::torch_set_num_threads(2L)
reps <- as.integer(commandArgs(trailingOnly = TRUE)[1] %||% 5L)
out <- list()
for (r in seq_len(reps)) {
  set.seed(77 + r - 1L)
  J <- 150L
  g <- rep(seq_len(J), each = 4L)
  y <- rbinom(J * 4L, 1, plogis(0.2 + rnorm(J, 0, 1.5)[g]))
  d <- list(y = y, g = g)
  m_lap <- jaba({ s ~ half_normal(2); b0 ~ normal(0, 2); u ~ normal(0, s, dim = 150) |> laplace(); y ~ bernoulli(logit = b0 + u[g]) })
  m_q <- jaba({ s ~ half_normal(2); b0 ~ normal(0, 2); u ~ normal(0, s, dim = 150) |> quadrature(points = 25); y ~ bernoulli(logit = b0 + u[g]) })
  tm <- function(e) { t0 <- proc.time()[[3]]; v <- suppressWarnings(eval(e)); list(v = v, sec = proc.time()[[3]] - t0) }
  a <- tm(quote(jaba_fit(m_lap, d, method = "elgm")))
  b <- tm(quote(jaba_fit(m_lap, d, method = "elgm", control = list(laplace_is = 1000L))))
  q <- tm(quote(jaba_fit(m_q, d, method = "elgm")))
  # INLA：同一組先驗。s ~ half_normal(2) 換到 θ = log 精度：σ = exp(−θ/2)，|dσ/dθ| = σ/2
  hn <- "expression: sigma = exp(-theta/2); logdens = log(2) - 0.5*log(2*pi) - log(2) - sigma^2/8 + log(sigma/2); log_jacobian = 0; return(logdens);"
  df <- data.frame(y = y, g = g)
  ti <- tm(quote(inla(y ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = hn))), family = "binomial", data = df,
    control.fixed = list(mean.intercept = 0, prec.intercept = 1 / 4), control.compute = list(mlik = TRUE),
    num.threads = "2:1")))
  fi <- ti$v
  ms <- inla.tmarginal(function(x) 1 / sqrt(x), fi$marginals.hyperpar[[1]])
  s_inla <- inla.emarginal(function(x) x, ms)
  sd_inla <- sqrt(inla.emarginal(function(x) x^2, ms) - s_inla^2)
  row <- data.frame(rep = r,
    s_lap = a$v$summary$mean[1], s_is = b$v$summary$mean[1], s_q = q$v$summary$mean[1], s_inla = s_inla,
    sd_lap = a$v$summary$sd[1], sd_is = b$v$summary$sd[1], sd_q = q$v$summary$sd[1], sd_inla = sd_inla,
    b0_lap = a$v$summary$mean[2], b0_is = b$v$summary$mean[2], b0_q = q$v$summary$mean[2], b0_inla = fi$summary.fixed$mean[1],
    lml_lap = a$v$log_ml, lml_is = b$v$log_ml, lml_q = q$v$log_ml, lml_inla = fi$mlik[1, 1],
    sec_lap = a$sec, sec_is = b$sec, sec_q = q$sec, sec_inla = ti$sec)
  print(row, digits = 5)
  out[[r]] <- row
}
res <- do.call(rbind, out)
dir.create("results", showWarnings = FALSE)
write.csv(res, "results/ri_logit.csv", row.names = FALSE)
cat("INLA", as.character(packageVersion("INLA")), "\n")
print(colMeans(res[, -1]), digits = 5)
