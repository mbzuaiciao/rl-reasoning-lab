# Base-R canonical reference calculations. No packages beyond stats required.
# Define bank_root before sourcing; usable under native R or WebR.
if (file.exists(file.path(bank_root, "freeze.json"))) stop("Frozen bank: refuse overwrite")
options(digits = 17, warn = 2)
index <- read.delim(file.path(bank_root, "private/index.tsv"), stringsAsFactors = FALSE)
results <- lapply(seq_len(nrow(index)), function(i) {
  row <- index[i, ]
  d <- read.csv(file.path(bank_root, row$csv_path), check.names = FALSE)
  x <- d[[row$x]]; y <- d[[row$y]]
  g <- d[[row$group]]; z <- d[[row$z]]
  df <- NA_real_
  if (row$method == "welch") {
    a <- y[g == 1]; b <- y[g == 0]
    fit <- t.test(a, b, var.equal = FALSE)
    statistic <- unname(fit$statistic); df <- unname(fit$parameter)
    estimate <- mean(a) - mean(b); p <- fit$p.value
    va <- var(a)/length(a); vb <- var(b)/length(b)
    nu <- (va + vb)^2 / (va^2/(length(a)-1) + vb^2/(length(b)-1))
    alt <- 2*pt(-abs((mean(a)-mean(b))/sqrt(va+vb)), nu)
  } else if (row$method == "paired_t") {
    fit <- t.test(y, x, paired = TRUE)
    statistic <- unname(fit$statistic); df <- unname(fit$parameter)
    estimate <- mean(y-x); p <- fit$p.value
    alt <- t.test(y-x)$p.value
  } else if (row$method == "fisher_exact") {
    tab <- table(factor(g, levels = c(0, 1)), factor(y, levels = c(0, 1)))
    p <- fisher.test(tab, alternative = "two.sided")$p.value
    alt <- fisher.test(tab[2:1, ], alternative = "two.sided")$p.value
    statistic <- unname(tab[1, 2]); estimate <- mean(y[g == 1])-mean(y[g == 0])
  } else if (row$method == "mcnemar_exact") {
    b <- sum(x == 0 & y == 1); c <- sum(x == 1 & y == 0)
    p <- if (b+c == 0) 1 else binom.test(b, b+c, p = 0.5)$p.value
    alt <- if (b+c == 0) 1 else min(1, 2*pbinom(min(b, c), b+c, 0.5))
    statistic <- b; estimate <- mean(y-x)
  } else if (row$method %in% c("ols_marginal", "ols_adjusted")) {
    frame <- data.frame(y = y, g = g, z = z)
    adjusted <- row$method == "ols_adjusted"
    fit <- if (adjusted) lm(y ~ g + z, frame) else lm(y ~ g, frame)
    reduced <- if (adjusted) lm(y ~ z, frame) else lm(y ~ 1, frame)
    coef <- summary(fit)$coefficients["g", ]
    estimate <- unname(coef[1]); statistic <- unname(coef[3])
    df <- df.residual(fit); p <- unname(coef[4])
    alt <- anova(reduced, fit)$`Pr(>F)`[2]
  } else if (row$method %in% c("pearson", "spearman_t")) {
    ordinal <- row$method == "spearman_t"
    fit <- if (ordinal) cor.test(x, y, method = "spearman", exact = FALSE,
                                continuity = FALSE) else cor.test(x, y, method = "pearson")
    estimate <- unname(fit$estimate); df <- length(x)-2
    statistic <- estimate * sqrt(df / (1-estimate^2)); p <- fit$p.value
    u <- if (ordinal) rank(x, ties.method = "average") else x
    v <- if (ordinal) rank(y, ties.method = "average") else y
    alt <- summary(lm(v ~ u))$coefficients[2, 4]
  } else stop("Unknown reference method")
  data.frame(task_id = row$task_id, method = row$method, statistic = statistic,
             df = df, estimate = estimate, p_value = p, alternative_p = alt)
})
write.table(do.call(rbind, results), file.path(bank_root, "private/r_reference.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
writeLines(c(R.version.string, paste("stats", packageVersion("stats"))),
           file.path(bank_root, "private/r_version.txt"))
