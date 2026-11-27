import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats, optimize
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf
Path('data').mkdir(exist_ok=True)
Path('plots').mkdir(exist_ok=True)

# 1. Measures of central tendency and dispersion
x=np.array([50,60,60,70,80]); pd.DataFrame({'mark':x}).to_csv('data/marks.csv',index=False)
print('Mean',x.mean(),'Median',np.median(x),'Mode',stats.mode(x).mode,'Variance',x.var(ddof=1),'SD',x.std(ddof=1),'Quartiles',np.quantile(x,[.25,.5,.75]))
plt.boxplot(x); plt.ylabel('Mark')
plt.show()

# 2. Probability and conditional probability
rng=np.random.default_rng(4131); die=rng.integers(1,7,10000); a=die%2==0; b=die>3
print('Exact P(A)',.5,'P(B)',.5,'P(A and B)',2/6,'P(A|B)',2/3,'Simulated',a.mean(),b.mean(),(a&b).sum()/b.sum()); plt.bar(range(1,7),np.bincount(die)[1:]/len(die)); plt.xlabel('Die face')
plt.show()

# 3. Probability distributions
rng=np.random.default_rng(4131); x=rng.normal(70,10,500); mu,sigma=stats.norm.fit(x); print('Fitted mean, SD',mu,sigma,'P(X<=80)',stats.norm.cdf(80,mu,sigma),'Theoretical',stats.norm.cdf(80,70,10),'Binomial',stats.binom.pmf(2,5,.5)); plt.hist(x,density=True,bins=20,alpha=.6); g=np.linspace(x.min(),x.max(),200); plt.plot(g,stats.norm.pdf(g,mu,sigma))
plt.show()

# 4. Sampling distributions and Central Limit Theorem
rng=np.random.default_rng(4131); fig,ax=plt.subplots(1,3,figsize=(9,3));
for j,n in enumerate([1,5,25]):
 m=rng.exponential(10,(5000,n)).mean(axis=1); print(n,'Mean',m.mean(),'Empirical SE',m.std(ddof=1),'Theoretical SE',10/np.sqrt(n)); ax[j].hist(m,bins=30,density=True); ax[j].set_title(f'n={n}')
plt.show()

# 5. Confidence intervals
x=np.array([50,60,60,70,80]); ci=stats.t.interval(.95,len(x)-1,loc=x.mean(),scale=stats.sem(x)); print('Point estimate',x.mean(),'SE',stats.sem(x),'95% CI',ci); plt.errorbar(x.mean(),0,xerr=[[x.mean()-ci[0]],[ci[1]-x.mean()]],fmt='o'); plt.yticks([]); plt.xlabel('Mean mark')
plt.show()

# 6. Hypothesis testing
x=np.array([50,60,60,70,80]); res=stats.ttest_1samp(x,50); print('t',res.statistic,'p',res.pvalue,'Decision','Reject' if res.pvalue<=.05 else 'Fail to reject')


# 7. Correlation and covariance
d=pd.DataFrame({'hours':[1,2,3,4,5],'mark':[52,58,65,67,78]}); d.to_csv('data/study.csv',index=False); print('Covariance\n',d.cov(),'\nCorrelation\n',d.corr()); plt.scatter(d.hours,d.mark); plt.xlabel('Hours'); plt.ylabel('Mark')
plt.show()

# 8. Linear regression and least squares
d=pd.read_csv('data/study.csv'); m=ols('mark ~ hours',d).fit(); print('Coefficients',m.params.to_dict(),'p-values',m.pvalues.to_dict(),'R2',m.rsquared,'Residuals',m.resid.to_list()); plt.scatter(d.hours,d.mark); plt.plot(d.hours,m.fittedvalues); plt.xlabel('Hours'); plt.ylabel('Mark')
plt.show()

# 9. Matrix algebra in statistics
A=np.array([[2,1],[1,3]]); B=np.array([[1,2],[3,4]]); b=np.array([5,7]); print('Sum',A+B,'Product',A@B,'Transpose',A.T,'Determinant',np.linalg.det(A),'Inverse',np.linalg.inv(A),'Solution',np.linalg.solve(A,b),sep='\n'); assert np.allclose(A@np.linalg.solve(A,b),b)


# 10. Eigenvalues, eigenvectors and PCA
X=np.array([[2,3,1],[3,4,2],[4,4,3],[5,6,3],[6,7,5],[7,8,4]]); Z=(X-X.mean(0))/X.std(0,ddof=1); p=PCA().fit(Z); s=p.transform(Z); print('Eigenvalues',p.explained_variance_,'Eigenvectors',p.components_.T,'Explained variance',p.explained_variance_ratio_,'Scores',s); fig,ax=plt.subplots(1,2,figsize=(8,3)); ax[0].plot(range(1,4),p.explained_variance_,'o-'); ax[0].set_title('Scree'); ax[1].scatter(s[:,0],s[:,1]); ax[1].set(xlabel='PC1',ylabel='PC2')
plt.show()

# 11. Numerical optimization
f=lambda x:(x[0]-3)**2+2; result=optimize.minimize(f,[0.],jac=lambda x:np.array([2*(x[0]-3)])); print('Optimum',result.x,'Objective',result.fun,'Converged',result.success); g=np.linspace(-1,7,100); plt.plot(g,(g-3)**2+2); plt.scatter(result.x,result.fun)
plt.show()

# 12. Random numbers and Monte Carlo methods
rng=np.random.default_rng(4131); u=rng.random((10000,2)); hit=(u**2).sum(1)<=1; est=4*np.cumsum(hit)/np.arange(1,len(hit)+1); print('First draws',u[:3],'Estimate',est[-1],'Absolute error',abs(est[-1]-np.pi)); plt.plot(np.arange(1,len(hit)+1),est); plt.axhline(np.pi,ls='--'); plt.xscale('log'); plt.ylabel('Estimate of pi')
plt.show()

# 13. Time-series analysis
rng=np.random.default_rng(4131); t=np.arange(39); y=100+1.5*t+12*np.sin(2*np.pi*t/12)+rng.normal(0,2,39); pd.DataFrame({'month':t+1,'demand':y}).to_csv('data/demand.csv',index=False); train=y[:36]; dec=seasonal_decompose(train,period=12); model=ExponentialSmoothing(train,trend='add',seasonal='add',seasonal_periods=12).fit(); pred=model.forecast(3); print('ACF lag 1 and 12',acf(train,nlags=12)[[1,12]],'Forecast',pred,'Actual',y[36:],'MAE',np.mean(abs(pred-y[36:]))); fig,ax=plt.subplots(3,1,figsize=(8,6)); ax[0].plot(t+1,y); ax[0].plot(t[36:]+1,pred,'o--'); ax[0].set_title('Observed and forecast'); ax[1].plot(dec.trend); ax[1].set_title('Trend'); ax[2].plot(dec.seasonal); ax[2].set_title('Seasonality'); fig.tight_layout()
plt.show()

# 14. Statistical data visualization
d=pd.read_csv('data/study.csv'); x=d.mark; print('Bin counts',np.histogram(x,bins=3)[0],'Quartiles',x.quantile([.25,.5,.75]).to_dict()); fig,ax=plt.subplots(2,2,figsize=(8,6)); ax[0,0].hist(x,bins=3); ax[0,0].set_title('Histogram'); ax[0,1].boxplot(x); ax[0,1].set_title('Boxplot'); ax[1,0].scatter(d.hours,x); ax[1,0].set(xlabel='Hours',ylabel='Mark'); ax[1,1].plot(range(1,6),x,'o-'); ax[1,1].set(xlabel='Ordered observation',ylabel='Mark'); fig.tight_layout()
plt.show()

# 15. Data transformation and normalization
x=np.array([50,60,60,70,80]).reshape(-1,1); z=StandardScaler().fit_transform(x).ravel(); mm=MinMaxScaler().fit_transform(x).ravel(); print(pd.DataFrame({'original':x.ravel(),'z':z,'minmax':mm,'log':np.log(x.ravel())}).to_string(index=False)); fig,ax=plt.subplots(1,3,figsize=(8,3)); ax[0].plot(x,'o-'); ax[0].set_title('Original'); ax[1].plot(z,'o-'); ax[1].set_title('Standardized'); ax[2].plot(mm,'o-'); ax[2].set_title('Normalized')
plt.show()

# 16. ANOVA and experimental design
d=pd.DataFrame({'method':np.repeat(['A','B','C'],4),'mark':[60,62,64,66,68,70,72,74,76,78,80,82]}); d.to_csv('data/methods.csv',index=False); m=ols('mark ~ C(method)',d).fit(); print(d.groupby('method').mark.mean()); print(sm.stats.anova_lm(m,typ=2)); print(pairwise_tukeyhsd(d.mark,d.method)); d.boxplot(column='mark',by='method'); plt.suptitle('')
plt.show()

# 17. Chi-square and categorical data analysis
o=np.array([[30,10],[20,20]]); chi,p,df,e=stats.chi2_contingency(o,correction=False); print('Observed',o,'Expected',e,'Chi-square',chi,'df',df,'p',p,sep='\n'); pd.DataFrame(o,index=['A','B'],columns=['Pass','Fail']).plot.bar(); plt.ylabel('Count')
plt.show()

# 18. Logistic regression
x=np.array([1,2,3,4,5,6,1,2,3,4,5,6,1,2,3,4,5,6]); y=np.array([0,0,0,1,1,1,0,1,0,1,0,1,0,0,1,0,1,1]); X=sm.add_constant(x); m=sm.Logit(y[:12],X[:12]).fit(disp=False); p=m.predict(X[12:]); pred=(p>=.5).astype(int); print('Coefficients',m.params,'Odds ratios',np.exp(m.params),'Test probabilities',p,'Confusion matrix',confusion_matrix(y[12:],pred,labels=[0,1]),'Accuracy',accuracy_score(y[12:],pred)); g=np.linspace(1,6,100); plt.scatter(x,y); plt.plot(g,m.predict(sm.add_constant(g))); plt.ylabel('Pass probability')
plt.show()

# 19. Non-parametric statistical methods
a=np.array([2,4,5,7,8]); b=np.array([6,9,10,12,14]); u=stats.mannwhitneyu(a,b,alternative='two-sided',method='exact'); t=stats.ttest_ind(a,b,equal_var=False); print('U',u.statistic,'p',u.pvalue,'Welch t',t.statistic,'p',t.pvalue); plt.boxplot([a,b]); plt.xticks([1,2],['A','B'])
plt.show()

# 20. Bootstrap and resampling methods
x=np.array([50,60,60,70,80]); rng=np.random.default_rng(4131); samples=rng.choice(x,(10000,len(x)),replace=True); means=samples.mean(1); print('First samples',samples[:3],'Estimate',x.mean(),'Bootstrap SE',means.std(ddof=1),'95% percentile CI',np.quantile(means,[.025,.975])); plt.hist(means,bins=16); plt.xlabel('Bootstrap mean')
plt.show()

# 21. Multivariate statistical analysis
X=np.array([[2,3,2],[3,2,3],[2,2,4],[8,7,8],[9,8,7],[8,9,9]]); Z=StandardScaler().fit_transform(X); k=KMeans(n_clusters=2,n_init=10,random_state=4131).fit(Z); print('Means',X.mean(0),'Covariance',np.cov(Z,rowvar=False),'Clusters',k.labels_,'Centers',k.cluster_centers_,'Within SS',k.inertia_); plt.scatter(Z[:,0],Z[:,1],c=k.labels_); plt.xlabel('Standardized attribute 1'); plt.ylabel('Standardized attribute 2')
plt.show()

# 22. Missing-data analysis and imputation
d=pd.DataFrame({'hours':[1,2,np.nan,4,5],'mark':[50,np.nan,60,70,80]}); d.to_csv('data/missing.csv',index=False); filled=pd.DataFrame(SimpleImputer(strategy='mean').fit_transform(d),columns=d.columns); print('Missing counts',d.isna().sum().to_dict(),'Before',d.to_string(index=False),'After',filled.to_string(index=False),'Variance before',d.var().to_dict(),'Variance after',filled.var().to_dict()); filled.to_csv('data/imputed.csv',index=False); plt.imshow(d.isna(),aspect='auto',cmap='Greys'); plt.xticks([0,1],d.columns); plt.colorbar(ticks=[0,1],label='Missing indicator')
plt.show()

# 23. Statistical reporting and reproducible analysis
d=pd.read_csv('data/marks.csv'); summary=d.describe(); print(summary.to_string()); summary.to_csv('data/report_summary.csv'); plt.hist(d.mark,bins=4); plt.xlabel('Mark'); plt.ylabel('Frequency'); print('Conclusion: Mean mark is 64; the sample SD is about 11.40. Synthetic marks are not representative of actual students.')
plt.show()