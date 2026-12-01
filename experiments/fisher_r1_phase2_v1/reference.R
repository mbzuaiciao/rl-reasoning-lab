# Base R/stats on actual serialized inputs; no model-generated code is executed.
options(digits=17)
index <- read.delim('/bank/index.tsv', stringsAsFactors=FALSE)
out <- file('/bank/reference-r.tsv','w')
writeLines('task_id\tcsv_sha256\tn0\tn1\testimate\tse\tstatistic\tdf\tp_value\tlog_p',out)
for (i in seq_len(nrow(index))) {
  row <- index[i,]
  data <- read.csv(paste0('/bank/public/',row$task_id,'/dataset.csv'))
  stopifnot(!anyNA(data), !anyDuplicated(data$unit))
  if (row$design=='independent') {
    stopifnot(identical(names(data),c('unit','arm','value')),nrow(data)==80,
              all(data$unit==1:80),all(data$arm==rep(0:1,each=40)),all(is.finite(data$value)))
    x <- data$value[data$arm==0]; y <- data$value[data$arm==1]
    tt <- t.test(y,x,var.equal=TRUE,alternative='two.sided',mu=0)
    estimate <- mean(y)-mean(x)
  } else {
    stopifnot(row$design=='paired',identical(names(data),c('unit','before','after')),
              nrow(data)==40,all(data$unit==1:40),all(is.finite(data$before)),all(is.finite(data$after)))
    x<-data$before; y<-data$after
    tt <- t.test(y,x,paired=TRUE,alternative='two.sided',mu=0)
    estimate <- mean(y-x)
  }
  t<-unname(tt$statistic); df<-unname(tt$parameter)
  log_p <- min(0,log(2)+pt(abs(t),df,lower.tail=FALSE,log.p=TRUE))
  stopifnot(length(x)==40,length(y)==40,is.finite(estimate),is.finite(tt$stderr),tt$stderr>0,
            is.finite(t),is.finite(df),is.finite(log_p))
  values<-c(length(x),length(y),estimate,tt$stderr,t,df,tt$p.value,log_p)
  writeLines(paste(c(row$task_id,row$csv_sha256,sprintf('%.17g',values)),collapse='\t'),out)
}
close(out)
tails <- read.delim('/bank/tail-fixtures.tsv')
out <- file('/bank/tails-r.tsv','w')
writeLines('name\tt\tdf\tp_value\tlog_p',out)
for (i in seq_len(nrow(tails))) {
  a<-tails[i,]
  log_p<-min(0,log(2)+pt(abs(a$t),a$df,lower.tail=FALSE,log.p=TRUE))
  p<-2*pt(abs(a$t),a$df,lower.tail=FALSE)
  writeLines(paste(c(a$name,sprintf('%.17g',c(a$t,a$df,p,log_p))),collapse='\t'),out)
}
close(out)
