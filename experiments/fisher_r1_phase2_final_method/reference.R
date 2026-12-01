# Independent scalar reference using explicit individual paired differences.
input <- read.csv('/qualification/paired-tables.csv')
out <- file('/qualification/r-intervals.tsv','w')
writeLines('fixture\tconfidence\testimate\tvariance\tdf\tlow\thigh\testimable',out)
for (id in unique(input$fixture)) for (confidence in c(0.95,0.975)) {
  rows <- input[input$fixture==id,]
  stopifnot(nrow(rows)==6)
  means <- vars <- sizes <- numeric(6)
  for (h in seq_len(6)) {
    r <- rows[h,]
    differences <- c(rep(0,r$n00),rep(-1,r$n01),rep(1,r$n10),rep(0,r$n11))
    sizes[h] <- length(differences)
    means[h] <- mean(differences)
    vars[h] <- var(differences)
  }
  stopifnot(all(sizes==c(32,16,16,32,16,16)))
  w <- sizes/128
  estimate <- sum(w*means)
  v <- w^2*vars/sizes
  variance <- sum(v)
  estimable <- variance>0
  if (estimable) {
    df <- variance^2/sum(v^2/(sizes-1))
    half <- qt((1+confidence)/2,df)*sqrt(variance)
    low <- max(-1,estimate-half); high <- min(1,estimate+half)
    df_text <- sprintf('%.17g',df)
  } else { df_text<-'NA'; low<- -1; high<-1 }
  writeLines(paste(c(id,confidence,sprintf('%.17g',estimate),sprintf('%.17g',variance),
                    df_text,sprintf('%.17g',low),sprintf('%.17g',high),estimable),collapse='\t'),out)
}
close(out)
