# BIT 4131 — all 23 topics
# Run from repository root. Uses base R and stats.
dir.create("data",showWarnings=FALSE)
dir.create("plots",showWarnings=FALSE)
pdf("plots/R_figures.pdf",width=8,height=6)

# 1. Measures of central tendency and dispersion
cat("\nTopic 1: Measures of central tendency and dispersion\n")
x <- c(50,60,60,70,80)
print(c(mean=mean(x),median=median(x),mode=as.numeric(names(which.max(table(x)))),variance=var(x),sd=sd(x)))
print(quantile(x)); boxplot(x,ylab='Mark')

# 2. Probability and conditional probability
cat("\nTopic 2: Probability and conditional probability\n")
set.seed(4131); d <- sample(1:6,10000,replace=TRUE); a <- d%%2==0; b <- d>3
print(c(exactA=.5,exactB=.5,exactJoint=2/6,exactConditional=2/3,simA=mean(a),simB=mean(b),simConditional=mean(a[b]))); barplot(table(d)/length(d))

# 3. Probability distributions
cat("\nTopic 3: Probability distributions\n")
set.seed(4131); x <- rnorm(500,70,10); mu <- mean(x); sigma <- sqrt(mean((x-mu)^2)); print(c(mu=mu,sigma=sigma,fitted=pnorm(80,mu,sigma),theoretical=pnorm(80,70,10),binomial=dbinom(2,5,.5))); hist(x,probability=TRUE); curve(dnorm(x,mu,sigma),add=TRUE)

# 4. Sampling distributions and Central Limit Theorem
cat("\nTopic 4: Sampling distributions and Central Limit Theorem\n")
set.seed(4131); par(mfrow=c(1,3)); for(n in c(1,5,25)){m<-rowMeans(matrix(rexp(5000*n,rate=.1),nrow=5000)); print(c(n=n,mean=mean(m),SE=sd(m),theoretical=10/sqrt(n))); hist(m,main=paste('n=',n),probability=TRUE)}; par(mfrow=c(1,1))

# 5. Confidence intervals
cat("\nTopic 5: Confidence intervals\n")
x <- c(50,60,60,70,80); print(t.test(x,conf.level=.95));

# 6. Hypothesis testing
cat("\nTopic 6: Hypothesis testing\n")
x <- c(50,60,60,70,80); z<-t.test(x,mu=50); print(z); print(if(z$p.value<=.05) 'Reject' else 'Fail to reject')

# 7. Correlation and covariance
cat("\nTopic 7: Correlation and covariance\n")
d <- data.frame(hours=1:5,mark=c(52,58,65,67,78)); print(cov(d)); print(cor(d)); plot(d$hours,d$mark,xlab='Hours',ylab='Mark')

# 8. Linear regression and least squares
cat("\nTopic 8: Linear regression and least squares\n")
d <- data.frame(hours=1:5,mark=c(52,58,65,67,78)); m<-lm(mark~hours,d); print(summary(m)); print(residuals(m)); plot(d$hours,d$mark); abline(m)

# 9. Matrix algebra in statistics
cat("\nTopic 9: Matrix algebra in statistics\n")
A<-matrix(c(2,1,1,3),2,byrow=TRUE); B<-matrix(c(1,2,3,4),2,byrow=TRUE); b<-c(5,7); print(A+B); print(A%*%B); print(t(A)); print(det(A)); print(solve(A)); print(solve(A,b))

# 10. Eigenvalues, eigenvectors and PCA
cat("\nTopic 10: Eigenvalues, eigenvectors and PCA\n")
X<-matrix(c(2,3,1,3,4,2,4,4,3,5,6,3,6,7,5,7,8,4),ncol=3,byrow=TRUE); p<-prcomp(X,scale.=TRUE); print(p$sdev^2); print(p$rotation); print(p$sdev^2/sum(p$sdev^2)); print(p$x); plot(p,type='l'); plot(p$x[,1:2])

# 11. Numerical optimization
cat("\nTopic 11: Numerical optimization\n")
f<-function(x)(x-3)^2+2; r<-optim(0,f,gr=function(x)2*(x-3),method='BFGS'); print(r); curve((x-3)^2+2,from=-1,to=7); points(r$par,r$value)

# 12. Random numbers and Monte Carlo methods
cat("\nTopic 12: Random numbers and Monte Carlo methods\n")
set.seed(4131); u<-matrix(runif(20000),ncol=2); hit<-rowSums(u^2)<=1; est<-4*cumsum(hit)/seq_along(hit); print(head(u,3)); print(tail(est,1)); plot(est,type='l',log='x'); abline(h=pi,lty=2)

# 13. Time-series analysis
cat("\nTopic 13: Time-series analysis\n")
set.seed(4131); t<-0:38; y<-100+1.5*t+12*sin(2*pi*t/12)+rnorm(39,0,2); train<-ts(y[1:36],frequency=12); d<-decompose(train); plot(d); print(acf(train,lag.max=12,plot=FALSE)$acf[c(2,13)]); m<-HoltWinters(train,seasonal='additive'); p<-predict(m,n.ahead=3); print(p); print(mean(abs(as.numeric(p)-y[37:39]))); plot(m)

# 14. Statistical data visualization
cat("\nTopic 14: Statistical data visualization\n")
x<-c(52,58,65,67,78); h<-1:5; par(mfrow=c(2,2)); hist(x); boxplot(x); plot(h,x); plot(seq_along(x),x,type='b'); par(mfrow=c(1,1)); print(quantile(x))

# 15. Data transformation and normalization
cat("\nTopic 15: Data transformation and normalization\n")
x<-c(50,60,60,70,80); z<-(x-mean(x))/sqrt(mean((x-mean(x))^2)); mm<-(x-min(x))/(max(x)-min(x)); print(data.frame(original=x,z=z,minmax=mm,log=log(x))); par(mfrow=c(1,3)); plot(x,type='b'); plot(z,type='b'); plot(mm,type='b'); par(mfrow=c(1,1))

# 16. ANOVA and experimental design
cat("\nTopic 16: ANOVA and experimental design\n")
d<-data.frame(method=factor(rep(c('A','B','C'),each=4)),mark=c(60,62,64,66,68,70,72,74,76,78,80,82)); m<-aov(mark~method,d); print(aggregate(mark~method,d,mean)); print(summary(m)); print(TukeyHSD(m)); boxplot(mark~method,d)

# 17. Chi-square and categorical data analysis
cat("\nTopic 17: Chi-square and categorical data analysis\n")
o<-matrix(c(30,10,20,20),2,byrow=TRUE); z<-chisq.test(o,correct=FALSE); print(o); print(z$expected); print(z); barplot(t(o),beside=TRUE,legend.text=c('Pass','Fail'))

# 18. Logistic regression
cat("\nTopic 18: Logistic regression\n")
x<-rep(1:6,3); y<-c(0,0,0,1,1,1,0,1,0,1,0,1,0,0,1,0,1,1); d<-data.frame(x,y); m<-glm(y~x,data=d[1:12,],family=binomial()); p<-predict(m,d[13:18,],type='response'); pr<-as.integer(p>=.5); print(coef(m)); print(exp(coef(m))); print(p); print(table(factor(y[13:18],levels=0:1),factor(pr,levels=0:1))); print(mean(pr==y[13:18])); plot(x,y); g<-seq(1,6,length.out=100); lines(g,predict(m,data.frame(x=g),type='response'))

# 19. Non-parametric statistical methods
cat("\nTopic 19: Non-parametric statistical methods\n")
a<-c(2,4,5,7,8); b<-c(6,9,10,12,14); print(wilcox.test(a,b,exact=TRUE)); print(t.test(a,b)); boxplot(a,b,names=c('A','B'))

# 20. Bootstrap and resampling methods
cat("\nTopic 20: Bootstrap and resampling methods\n")
set.seed(4131); x<-c(50,60,60,70,80); s<-replicate(10000,sample(x,length(x),replace=TRUE)); m<-colMeans(s); print(s[,1:3]); print(c(estimate=mean(x),SE=sd(m))); print(quantile(m,c(.025,.975))); hist(m)

# 21. Multivariate statistical analysis
cat("\nTopic 21: Multivariate statistical analysis\n")
X<-matrix(c(2,3,2,3,2,3,2,2,4,8,7,8,9,8,7,8,9,9),ncol=3,byrow=TRUE); Z<-scale(X)*sqrt(nrow(X)/(nrow(X)-1)); set.seed(4131); k<-kmeans(Z,2,nstart=10); print(colMeans(X)); print(cov(Z)); print(k$cluster); print(k$centers); print(k$tot.withinss); plot(Z[,1:2],col=k$cluster,pch=19)

# 22. Missing-data analysis and imputation
cat("\nTopic 22: Missing-data analysis and imputation\n")
d<-data.frame(hours=c(1,2,NA,4,5),mark=c(50,NA,60,70,80)); print(colSums(is.na(d))); print(d); f<-d; for(j in seq_along(f)) f[is.na(f[[j]]),j]<-mean(f[[j]],na.rm=TRUE); print(f); print(sapply(d,var,na.rm=TRUE)); print(sapply(f,var)); image(t(is.na(d))*1,axes=FALSE,col=c('white','black')); axis(1,at=c(0,1),labels=names(d))

# 23. Statistical reporting and reproducible analysis
cat("\nTopic 23: Statistical reporting and reproducible analysis\n")
d<-data.frame(mark=c(50,60,60,70,80)); print(summary(d$mark)); print(sd(d$mark)); write.csv(data.frame(mean=mean(d$mark),sd=sd(d$mark)), 'data/r_report_summary.csv',row.names=FALSE); hist(d$mark); cat('Conclusion: Mean mark is 64; sample SD is about 11.40. Synthetic data only.\n')
dev.off()