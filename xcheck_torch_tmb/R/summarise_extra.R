fs <- list.files("results", "\\.rds$", full.names = TRUE)
rows <- list()
for (f in fs) {
  x <- readRDS(f)
  for (nm in c("louis", "anvl")) {
    e <- x[[nm]]
    if (is.null(e)) next
    rows[[length(rows) + 1]] <- data.frame(model = x$model, rep = x$rep, engine = nm, ok = e$ok,
      unsupported = !e$ok && grepl("cannot be used", e$err), conv = as.numeric(e$conv %||% NA),
      delta_vs_tmb = e$delta_vs_tmb, dpar = e$max_dpar_vs_tmb, sec = e$sec, warm_sec = e$warm_sec,
      tmb_sec = x$tmb_sec, torch_sec = x$torch_sec, delta_torch = x$delta, err = substr(e$err, 1, 90))
  }
}
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a
r <- do.call(rbind, rows)
write.csv(r, "results_extra.csv", row.names = FALSE)
s <- do.call(rbind, lapply(split(r, list(r$model, r$engine), drop = TRUE), function(x) {
  ok <- x$ok & x$conv %in% 0
  data.frame(model = x$model[1], engine = x$engine[1], n = nrow(x), ok_conv = sum(ok), unsupported = sum(x$unsupported),
    other_err = sum(!x$ok & !x$unsupported),
    max_abs_delta = if (any(ok)) max(abs(x$delta_vs_tmb[ok])) else NA, median_delta = if (any(ok)) median(x$delta_vs_tmb[ok]) else NA,
    max_dpar = if (any(ok)) max(x$dpar[ok], na.rm = TRUE) else NA,
    sec_med = median(x$sec), warm_med = median(x$warm_sec, na.rm = TRUE), tmb_med = median(x$tmb_sec), torch_med = median(x$torch_sec))
}))
print(s, digits = 3, row.names = FALSE)
cat("\nother errors:\n"); print(unique(r$err[!r$ok & !r$unsupported]))
