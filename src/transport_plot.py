"""Plot aggregate results, run from repository root."""
import pandas as pd
import matplotlib.pyplot as plt
b=pd.read_csv('results/transport_bins.csv')
d=pd.read_csv('results/transport_decision.csv').query('weighted==0')
fig,(left,right)=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
left.plot([0,.9],[0,.9],ls=':',color='gray',label='Ideal')
right.axhline(0,ls=':',color='gray',label='Flag none')
for k,c,m in [('BRFSS','#15425b','o'),('Adapted','#b43f14','s')]:
    f=b[b['sample']==k]
    label='Frozen' if k=='BRFSS' else 'Recalibrated'
    left.plot(f.predicted,f.observed,marker=m,color=c,label=label)
    g=d[d['sample']==k]
    right.plot(g.threshold,g.net,marker=m,color=c,label=label)
left.set(xlabel='Mean predicted probability',ylabel='Observed proportion',title='A   Calibration',xlim=(0,.9),ylim=(0,.9))
right.set(xlabel='Illustrative cutoff',ylabel='Net benefit',title='B   Decision analysis',xticks=g.threshold)
for ax in (left,right):
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=9)
    ax.grid(alpha=.14)
for ext in ['png','pdf']:
    fig.savefig('results/transport_plot.'+ext,dpi=600)
