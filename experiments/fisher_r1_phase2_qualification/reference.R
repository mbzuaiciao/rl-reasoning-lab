# Base R/stats only; eight tiny development fixtures, not the final bank.
options(digits=17)
input <- read.csv('/qualification/fixtures.csv', check.names=FALSE)
out <- file('/qualification/r-fixtures.tsv', 'w')
writeLines('fixture\tstatus\testimate\tse\tstatistic\tdf\tp_value', out)
for (id in unique(input$fixture)) {
  x <- input[input$fixture == id, ]
  stopifnot(!anyNA(x), !anyDuplicated(x$unit), all(is.finite(x$x)), all(is.finite(x$y)))
  tt <- tryCatch(t.test(x$y, x$x, paired=x$design[1]=='paired', var.equal=TRUE), error=function(e) NULL)
  if (is.null(tt)) {
    writeLines(paste(id, 'blocked', 'NA', 'NA', 'NA', 'NA', 'NA', sep='\t'), out)
  } else {
    values <- c(mean(x$y)-mean(x$x), tt$stderr, unname(tt$statistic), unname(tt$parameter), tt$p.value)
    writeLines(paste(c(id, 'ok', sprintf('%.17g',values)), collapse='\t'), out)
  }
}
close(out)
out <- file('/qualification/r-power.tsv', 'w')
writeLines('design\tdf\tncp\tpower', out)
for (design in c('independent','paired')) {
  df <- if (design=='independent') 78 else 39
  ncp <- if (design=='independent') 0.8*sqrt(20) else 0.55*sqrt(40)
  crit <- qt(0.975, df)
  power <- pt(-crit,df,ncp=ncp) + pt(crit,df,ncp=ncp,lower.tail=FALSE)
  writeLines(paste(c(design,sprintf('%.17g',c(df,ncp,power))),collapse='\t'),out)
}
close(out)

# Independent scalar implementation: base-R prop.test supplies marginal Wilson
# bounds, then explicit corrected phi and independent-stratum MOVER composition.
tables <- read.csv('/qualification/paired-tables.csv')
out <- file('/qualification/r-intervals.tsv','w')
writeLines('fixture\tconfidence\testimate\tlow\thigh',out)
for (id in unique(tables$fixture)) for (confidence in c(0.95,0.975)) {
  x <- tables[tables$fixture==id,]
  estimates <- lowers <- uppers <- weights <- numeric(6)
  for (h in seq_len(6)) {
    a<-x$n00[h]; b<-x$n01[h]; c<-x$n10[h]; d<-x$n11[h]; n<-a+b+c+d
    p<-(c+d)/n; q<-(b+d)/n
    cp<-suppressWarnings(prop.test(c+d,n,correct=FALSE,conf.level=confidence))$conf.int
    cq<-suppressWarnings(prop.test(b+d,n,correct=FALSE,conf.level=confidence))$conf.int
    denom<-sqrt((a+b)*(c+d)*(a+c)*(b+d))
    det<-a*d-b*c
    numerator<-if (det>0) max(det-n/2,0) else det
    rho<-if (denom==0) 0 else numerator/denom
    estimates[h]<-p-q; weights[h]<-n/128
    lowers[h]<-sqrt(max(0,(p-cp[1])^2+(cq[2]-q)^2-2*rho*(p-cp[1])*(cq[2]-q)))
    uppers[h]<-sqrt(max(0,(cp[2]-p)^2+(q-cq[1])^2-2*rho*(cp[2]-p)*(q-cq[1])))
  }
  estimate<-sum(weights*estimates)
  limits<-c(estimate,max(-1,estimate-sqrt(sum((weights*lowers)^2))),min(1,estimate+sqrt(sum((weights*uppers)^2))))
  writeLines(paste(c(id,confidence,sprintf('%.17g',limits)),collapse='\t'),out)
}
close(out)
writeLines(R.version.string,'/qualification/r-version.txt')

# Post-failure diagnostic, independent algorithm: condition on M discordants,
# then B|M binomial. Python instead convolves individual trinomial differences.
out <- file('/qualification/r-fallback.tsv','w')
writeLines('q\tpower',out)
h <- sqrt(2*log(2/0.05)/128)
for (q in c(0.2,0.5,0.65,1)) {
  m <- 0:128
  theta <- (q-0.2)/(2*q)
  power <- sum(dbinom(m,128,q)*pbinom(floor((m-128*h)/2),m,theta))
  writeLines(paste(sprintf('%.17g',c(q,power)),collapse='\t'),out)
}
close(out)
