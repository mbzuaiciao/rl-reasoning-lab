# Independent base-R oracle. Reads only the thirteen constructed raw-data fixtures.
# No Python formulas, sufficient-statistic verifier, or response parser imported.
con <- file("/qualification/raw.tsv", open="rt")
raw <- read.delim(con, stringsAsFactors=FALSE)
close(con)
result <- lapply(unique(raw$id), function(id) {
  rows <- raw[raw$id == id, ]
  x <- rows$value[rows$group == "x"]
  y <- rows$value[rows$group == "y"]
  paired <- rows$paired[1] == 1
  fit <- t.test(x, y, paired=paired, var.equal=!paired,
                alternative="two.sided", mu=0)
  # Independent t.test estimate has two means; paired has a mean difference.
  effect <- if (paired) unname(fit$estimate) else diff(rev(unname(fit$estimate)))
  data.frame(id=id, nx=length(x), ny=length(y), mean_x=mean(x), mean_y=mean(y),
             sd_x=sd(x), sd_y=sd(y), rho=if (paired) cor(x,y) else NA_real_,
             effect=effect, se=fit$stderr, statistic=unname(fit$statistic),
             df=unname(fit$parameter), p=fit$p.value,
             decision=if (fit$p.value < .05) "reject" else "fail_to_reject")
})
result <- do.call(rbind, result)
options(digits=17)
write.table(result, "/qualification/r_reference.tsv", sep="\t", quote=FALSE,
            row.names=FALSE, na="NA")
writeLines(R.version.string, "/qualification/r_version.txt")
