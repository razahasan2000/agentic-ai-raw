import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
data=Path('revision')
for name,keys in [('stress','model scenario'),('stress_groups','model scenario group'),('stress_simulations','scenario'),('recourse','cycle model'),('monitor','cycle threshold'),('temporal','cycle model'),('condition','group method'),('guard','cycle factor group'),('transfer_groups','group method'),('transfer','sample weighted'),('excluded','cycle model')]:
 a=pd.read_csv((data if (data/(name+'.csv')).exists() else Path('results'))/(name+'.csv'))
 def ratio(i,j):a[i+'_per_'+j]=a[i]/a[j].replace(0,np.nan)
 if name=='stress_simulations':
  ratio('tier_change','shared');ratio('norm_sum','both');ratio('valid','high');ratio('strict','high')
 if name=='recourse':
  for k in ['strict','relaxed','filter','plain','pair']:
   ratio(k,'high');ratio(k+'_norm_sum',k)
  ratio('pair','complete')
 if name=='monitor':
  for k in ['strict','radius15','relaxed','tp']:ratio(k,'high')
  ratio('tp','positive');ratio('high','n')
 assert a.groupby(keys.split()).size().eq(20).all()
 b=a.drop(columns='seed').groupby(keys.split()).agg(['mean','std','count'])
 b.columns=['_'.join(i) for i in b.columns];b.to_csv(data/(name+'_summary.csv'))
a=pd.read_csv(data/'bins.csv')
fig,axes=plt.subplots(1,2,figsize=(8.8,3.55),layout='constrained')
for ax,k,end,title in zip(axes,['width','quantile'],[.88,.54],['A   Fixed width (0.10)','B   Approximate deciles']):
 ax.plot([0,end],[0,end],ls='--',c='#849598',lw=1)
 for m,shape,c,t in [('BRFSS','o','#123f60','Frozen'),('Adapted','s','#b74c2e','Recalibrated')]:
  z=a[(a.model==m)&(a.type==k)]
  ax.errorbar(z.predicted,z.observed,yerr=np.maximum([z.observed-z.low,z.high-z.observed],0),fmt=shape+'-',c=c,capsize=2,ms=4,lw=1.4,label=t)
 ax.set(xlim=(-.01,end),ylim=(-.02,end),xlabel='Mean predicted probability')
 ax.set_title(title,loc='left',fontweight='bold',color='#123f60')
 ax.grid(alpha=.2);ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Observed proportion');axes[0].legend(frameon=False,loc='upper left')
axes[0].text(.53,.072,'0 of 6',color='#b74c2e')
fig.savefig(data/'calibration.png',dpi=460)
