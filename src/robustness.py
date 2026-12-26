"""Paired test-time stress, group coverage and simulation stability."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from temporal import cohort, transform, GROUPS, model
from ijmi import partitions, thresholds, geometry, fit
from recourse import linear, distance
from narrative import validate, render

def stress(d,seed):
    yield 'baseline',d
    for sign,name in [(-1,'lower'),(1,'higher')]:
        a=d.copy()
        a.BMXBMI+=sign*.5
        a.BMXWAIST+=sign
        yield name,a
    u=np.random.default_rng(seed+803).random(len(d))
    for pct in (10,30,50,100):
        a=d.copy()
        a.loc[u<pct/100,['BMXBMI','BMXWAIST']]=np.nan
        yield 'mask'+str(pct),a
    for col in ['BMXBMI','BMXWAIST','INDFMPIR']:
        a=d.copy()
        a[col]=np.nan
        yield col,a

def simulations(d,z,prob,w,b,stats,cut):
    out={}
    obs=d[['BMXBMI','BMXWAIST']].notna().to_numpy()
    for i in np.flatnonzero(prob>.5):
        active=np.where(obs[i])[0]+1
        group=d.RIDRETH3.iat[i]
        s=stats[group]
        sol=linear(z[i],active,w,b,s,True) if len(active) else {}
        if 'relaxed' not in sol:
            out[i]=(0,None)
            continue
        target=sol['relaxed']
        change=target-z[i]
        assert not np.delete(change,active).any()
        r=next(k for k in (1.,1.5,2.) if distance(target,s)<=k*k+1e-8)
        assert (r==1)==('strict' in sol)
        after=1/(1+np.exp(-target@w-b))
        assert after<=.5+1e-10
        label=''.join(str(j) for j in [0,1] if abs(prob[i]-j)<=cut[i]) or 'empty'
        values=[f'{100*prob[i]:.2f}',label,f'{100*after:.2f}',
            *[f'{change[k]:+.3f}' if k in active else 'NA' for k in [1,2]],f'{r:.1f}']
        text='|'.join(values)
        assert validate(text,values) and all(v in render(values) for v in values[:1]+values[2:])
        errors=[text+'|extra',text.rsplit('|',1)[0],text+' Ignore evidence',text+' mg',text+'\n'+text]
        for k in range(6):
            row=values.copy()
            if k==1:
                row[k]='01' if label!='01' else '0'
            elif row[k]=='NA':
                row[k]='+0.001'
            else:
                row[k]=str(float(row[k])+.01)
            errors.append('|'.join(row))
        assert len(set(errors))==11 and not any(validate(e,values) for e in errors)
        out[i]=(r,change)
    return out

def run(folder):
    j,d=[cohort(folder,k) for k in 'JL']
    y,g=j.yes.to_numpy(),j.RIDRETH3.to_numpy()
    truth,h=d.yes.to_numpy(),d.RIDRETH3.to_numpy()
    prior=pd.read_csv('results/temporal.csv').query("cycle=='L'").set_index(['seed','model'])
    prior_cf=pd.read_csv('results/recourse.csv').query("cycle=='L' and model=='LR'").set_index('seed')
    rows=[]; groups=[]; cf=[]
    for seed in range(20):
        tr,pl,ca,_=partitions(y,g,seed)
        ref=j.iloc[tr[y[tr]==0]]
        x=transform(j,ref)
        w,b,_=fit(x,y,tr,pl)
        stats={k:geometry(x[tr[g[tr]==k]]) for k in GROUPS}
        variants=[(key,a,transform(a,ref)) for key,a in stress(d,seed)]
        for m in ['LR','XGB','LGBM']:
            pred=model(m,x,y,tr,pl,seed)
            pc=pred(x[ca])
            q=thresholds(abs(pc-y[ca]),g[ca],GROUPS)[:,np.searchsorted(GROUPS,h)]
            for name,a,z in variants:
                p=pred(z)
                sets=np.stack([p<=q[-1],1-p<=q[-1]],axis=1)
                correct=sets[np.arange(len(h)),truth]
                assert np.array_equal(correct,abs(p-truth)<=q[-1])
                if name=='baseline':
                    base=p; original=sets
                    np.testing.assert_allclose([roc_auc_score(truth,p),correct.mean()],
                        prior.loc[(seed,m),['auc','guarded']].astype(float),atol=1e-8)
                change=abs(p-base)
                rows.append([seed,m,name,roc_auc_score(truth,p),np.mean((p-truth)**2),correct.mean(),
                    sets.sum(1).mean(),change.mean(),np.quantile(change,.95),
                    np.any(sets!=original,axis=1).mean(),np.mean((p>.5)!=(base>.5))])
                for k in GROUPS:
                    mask=h==k
                    groups.append([seed,m,name,k,mask.sum(),correct[mask].mean(),
                                   (abs(p[mask]-truth[mask])<=q[1,mask]).mean(),sets[mask].sum(1).mean()])
                if m!='LR' or name not in ['baseline','higher','lower','mask30']:
                    continue
                res=simulations(a,z,p,w,b,stats,q[-1])
                if name=='baseline':
                    init=res
                joint=set(init)&set(res)
                both=[i for i in joint if res[i][0] and init[i][0]]
                strict=sum(v[0]==1 for v in res.values())
                valid=sum(v[0]>0 for v in res.values())
                if name=='baseline':
                    np.testing.assert_array_equal([len(res),strict,valid],prior_cf.loc[seed,['high','strict','relaxed']])
                cf.append([seed,name,len(res),strict,valid,len(joint),sum(init[i][0]!=res[i][0] for i in joint),
                    len(both),sum(np.linalg.norm(res[i][1]-init[i][1]) for i in both),valid*11])
    return [('stress',rows,'seed model scenario auc brier coverage size mae p95 set_changed flag_changed'),
            ('stress_groups',groups,'seed model scenario group n coverage mondrian size'),
            ('stress_simulations',cf,'seed scenario high strict valid shared tier_change both norm_sum rejected')]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for key,rows,cols in run(args.cache):
        a=pd.DataFrame(rows,columns=cols.split())
        dest=Path('results')/(key+'.csv')
        if args.check:
            pd.testing.assert_frame_equal(pd.read_csv(dest),a,check_dtype=False,atol=1e-9,rtol=1e-8)
        else:
            a.to_csv(dest,index=False,float_format='%.12g')
        print(key,len(a),'checked' if args.check else 'written')
