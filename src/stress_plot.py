"""Create the fourth manuscript figure and verify margins from six group counts."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

a=pd.read_csv('results/stress.csv')
g=pd.read_csv('results/stress_groups.csv')
keys=['seed','model','scenario']
assert len(a)==600 and len(g)==3600 and not a.duplicated(keys).any()
assert not g.duplicated(keys+['group']).any()
assert (g.coverage+1e-10>=g.mondrian).all()
for field in ['coverage','size']:
    actual=(g[field]*g.n).groupby([g[k] for k in keys]).sum()/6336
    np.testing.assert_allclose(actual,a.set_index(keys)[field].sort_index(),atol=1e-9)
x=[0,10,30,50,100]
order=['baseline','mask10','mask30','mask50','mask100']
fig,(l,r)=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
for name,label,color,marker in [('LR','Logistic','#036e72','o'),('XGB','XGBoost','#213654','s'),('LGBM','LightGBM','#b24516','x')]:
    sub=a[a.model==name].groupby('scenario').mean(numeric_only=True).loc[order]
    l.plot(x,sub.auc,label=label,color=color,marker=marker)
for group,label,color,marker in [(3,'White','#213654','s'),(4,'Black','#b24516','x'),(6,'Asian','#036e72','o')]:
    sub=g[(g.model=='XGB')&(g.group==group)].groupby('scenario').coverage.mean().loc[order]
    r.plot(x,sub*100,label=label,color=color,marker=marker)
r.axhline(90,ls=':',color='gray')
l.set(ylabel='AUROC',title='A    Discrimination')
r.set(ylabel='Guarded coverage (%)',title='B    Selected XGBoost groups')
for ax in [l,r]:
    ax.set_xticks(x)
    ax.set_xlabel('Probability of masking BMI and waist (%)')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=8,ncol=3,loc='lower left',bbox_to_anchor=(0,1.12))
    ax.grid(alpha=.15)
for ext in ['png','pdf']:
    fig.savefig('results/stress_plot.'+ext,dpi=600)
