# 模型與資料產生器（xcheck_torch_tmb）
xc_models <- c("lmm", "ri_logit", "ccrem1pl", "grm_cross", "ri_rasch")

xc_model <- function(id) {
  switch(id,
    lmm = jaba.ir::jaba_model({
      s ~ half_normal(2)
      se ~ half_normal(2)
      b0 ~ normal(0, 5)
      u ~ normal(0, s, dim = G) |> laplace()
      y ~ normal(b0 + u[g], se)
    }),
    ri_logit = jaba.ir::jaba_model({
      s ~ half_normal(2)
      b0 ~ normal(0, 2)
      u ~ normal(0, s, dim = G) |> laplace()
      y ~ bernoulli(logit = b0 + u[g])
    }),
    ccrem1pl = jaba.ir::jaba_model({
      mu ~ normal(0, 5)
      sigma_p ~ half_normal(2)
      sigma_i ~ half_normal(2)
      u_p ~ normal(0, sigma_p, dim = P) |> laplace()
      u_i ~ normal(0, sigma_i, dim = I) |> laplace()
      y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
    }),
    grm_cross = jaba.ir::jaba_model({
      cut ~ normal(0, 5, dim = c(NI, 4))
      lc ~ half_normal(3)
      lr ~ half_normal(3)
      beta ~ normal(0, 3)
      gamma ~ normal(0, 3)
      eta ~ normal(beta * x, 1, dim = J) |> laplace()
      xi ~ normal(gamma * z, 1, dim = K) |> laplace()
      y ~ ordered_logistic(lc * eta[stu] + lr * xi[ins], cut[item, ])
    }),
    ri_rasch = jaba.ir::jaba_model({
      mu_b ~ normal(0, 5)
      sd_b ~ gamma(2, 2)
      b ~ normal(mu_b, sd_b, dim = J) |> laplace()
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
      y ~ bernoulli(logit = theta[p] - b[i])
    }),
    stop("unknown model ", id))
}

xc_data <- function(id, seed) {
  set.seed(seed)
  switch(id,
    lmm = {
      G <- 40L
      g <- rep(seq_len(G), each = 5L)
      list(y = rnorm(200, 1 + rnorm(G, 0, 0.8)[g], 0.6), g = g, G = G)
    },
    ri_logit = {
      G <- 150L
      g <- rep(seq_len(G), each = 4L)
      list(y = rbinom(600, 1, plogis(0.2 + rnorm(G, 0, 1.5)[g])), g = g, G = G)
    },
    ccrem1pl = {
      P <- 200L
      I <- 20L
      d <- expand.grid(person = seq_len(P), item = seq_len(I))
      up <- rnorm(P, 0, 1)
      ui <- rnorm(I, 0, 0.8)
      list(y = rbinom(nrow(d), 1, plogis(-0.2 + up[d$person] + ui[d$item])), person = d$person, item = d$item, P = P, I = I)
    },
    grm_cross = {
      J <- 200L
      K <- 20L
      NI <- 10L
      x <- round(rnorm(J), 2)
      z <- round(rnorm(K), 2)
      eta <- 0.7 * x + rnorm(J)
      xi <- 0.3 * z + rnorm(K)
      pr <- expand.grid(stu = seq_len(J), ins = seq_len(K))
      pr <- pr[sort(sample.int(nrow(pr), round(0.1 * nrow(pr)))), ]
      # 切點固定間距加小的題目位移：每類都看得到（隨機切點會出現空的類別，最大概似跑到無限遠）
      cut0 <- outer(rnorm(NI, 0, 0.3), c(-2.4, -0.8, 0.8, 2.4), `+`)
      d <- pr[rep(seq_len(nrow(pr)), each = NI), ]
      d$item <- rep(seq_len(NI), nrow(pr))
      lin <- 1.41 * eta[d$stu] + 1 * xi[d$ins]
      u <- runif(nrow(d))
      cp <- plogis(lin - cut0[d$item, , drop = FALSE]) # P(y > c)
      y <- 1L + rowSums(u < cp)
      list(y = y, stu = d$stu, ins = d$ins, item = d$item, x = x, z = z, J = J, K = K, NI = NI)
    },
    ri_rasch = {
      N <- 300L
      J <- 15L
      d <- expand.grid(p = seq_len(N), i = seq_len(J))
      th <- rnorm(N)
      b <- rnorm(J, 0, 1)
      list(y = rbinom(nrow(d), 1, plogis(th[d$p] - b[d$i])), p = d$p, i = d$i, N = N, J = J)
    })
}
