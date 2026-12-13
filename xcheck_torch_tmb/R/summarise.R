fs <- list.files("results", "\\.rds$", full.names = TRUE)
r <- do.call(rbind, lapply(fs, function(f) { x <- readRDS(f); data.frame(model = x$model, rep = x$rep,
  torch_ok = x$torch_ok, tmb_ok = x$tmb_ok, torch_conv = as.numeric(x$torch_conv), tmb_conv = as.numeric(x$tmb_conv),
  backend = as.character(x$torch_backend), optimizer = as.character(x$torch_optimizer), delta = x$delta, max_dpar = x$max_dpar,
  torch_sec = x$torch_sec, tmb_sec = x$tmb_sec, tmb_err = x$tmb_err, torch_err = x$torch_err) }))
write.csv(r, "results_all.csv", row.names = FALSE)
both <- r$torch_ok & r$tmb_ok & r$torch_conv %in% 0 & r$tmb_conv %in% 0
s <- do.call(rbind, lapply(split(seq_len(nrow(r)), r$model), function(i) { x <- r[i, ]; b <- both[i]
  data.frame(model = x$model[1], n = nrow(x), both_conv = sum(b), tmb_fail = sum(!x$tmb_ok | !(x$tmb_conv %in% 0)),
    torch_fail = sum(!x$torch_ok | !(x$torch_conv %in% 0)), backend = paste(unique(x$backend), collapse = "/"),
    max_abs_delta = if (any(b)) max(abs(x$delta[b])) else NA, median_delta = if (any(b)) median(x$delta[b]) else NA,
    max_dpar = if (any(b)) max(x$max_dpar[b], na.rm = TRUE) else NA,
    torch_sec_med = median(x$torch_sec), tmb_sec_med = median(x$tmb_sec)) }))
print(s, digits = 3)
write.csv(s, "summary.csv", row.names = FALSE)
