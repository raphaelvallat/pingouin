# Reference values for chi2_gof in tests/test_contingency.py.
# Run from this directory with `Rscript test_contingency.R`.

options(digits = 17)
cat(R.version.string, "\n")
show_result <- function(result, ddof = 0L) {
  df <- result$parameter - ddof
  p <- if (ddof == 0L) result$p.value else pchisq(result$statistic, df, lower.tail = FALSE)
  cat(sprintf("chi2=%.16g  dof=%d  pval=%.16g\n", result$statistic, df, p))
}

show_result(chisq.test(c(18, 22, 20, 20)))
unequal <- chisq.test(c(28, 17, 5), p = c(0.5, 0.3, 0.2))
show_result(unequal)
show_result(unequal, ddof = 1L)
