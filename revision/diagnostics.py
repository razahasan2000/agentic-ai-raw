"""Additional NHANES diagnostics. Run with repository src on PYTHONPATH."""
from temporal import *
from ijmi import geometry,quantile
from recourse import linear,distance
from scipy.stats import gaussian_kde
from scipy.special import expit
from collections import defaultdict
import os

def guard(scores,g,factor):
    raw=[];v=[];ns=[]
    for k in GROUPS:
        a=scores[g==k];n=len(a);q=quantile(a)
        den=gaussian_kde(a,bw_method=factor*n**(-.2))(q)[0] if len(np.unique(a))>1 else 0
        raw.append(q);ns.append(n);v.append(.09/n/max(den,1e-6)**2)
    v=np.array(v);q=np.array(raw)
    T=max(0,q.var(ddof=1)-v.mean())
    m=np.average(q,weights=1/(T+v))
    return ns,q,np.maximum(q,(T*q+v*m)/(T+v)),v,T,m

def main():
    folder=Path(os.environ['CACHE'])
    frames={k:cohort(folder,k) for k in YEARS}
    results=defaultdict(list)
    prior=pd.read_csv('results/temporal.csv').set_index(['seed','cycle','model'])
    old=pd.read_csv('results/narrative_checks.csv').set_index('seed')
    stress=pd.read_csv('results/stress.csv').set_index(['seed','model','scenario'])
    for k,d in frames.items():
        results['cohorts'].append(dict(cycle=k,n=len(d),positive=d.yes.sum(),borderline=d.DIQ010.eq(3).sum(),age=d.RIDAGEYR.mean(),bmi=d.BMXBMI.mean(),waist=d.BMXWAIST.mean(),income=d.INDFMPIR.mean(),male=d.RIAGENDR.eq(1).mean(),missing_bmi=d.BMXBMI.isna().sum(),missing_waist=d.BMXWAIST.isna().sum(),missing_income=d.INDFMPIR.isna().sum()))
    for exclude in [False,True]:
        samples={k:(v[v.DIQ010!=3] if exclude else v) for k,v in frames.items()}
        j=samples['J'];l=samples['L']
        y=j.yes.to_numpy();g=j.RIDRETH3.to_numpy()
        for seed in range(20):
            print(exclude,seed,flush=True)
            tr,pl,ca,te=partitions(y,g,seed)
            ref=j.iloc[tr[y[tr]==0]]
            data={k:transform(v,ref) for k,v in samples.items()}
            x=data['J']
            for name in (['XGB'] if not exclude else ['LR','XGB','LGBM']):
                pred=model(name,x,y,tr,pl,seed)
                scores=abs(pred(x[ca])-y[ca])
                cuts=thresholds(scores,g[ca],GROUPS)
                for k,d in samples.items():
                    z=data[k]
                    if k=='J':z=z[te];d=d.iloc[te]
                    p=pred(z)
                    r=metrics(d,p,cuts)
                    if not exclude:
                        np.testing.assert_allclose([r[u] for u in r],prior.loc[(seed,k,name),list(r)].astype(float),atol=1e-8)
                    else:
                        results['excluded'].append(dict(seed=seed,model=name,cycle=k,**r))
                if exclude:continue
                for factor in [.5,1,2]:
                    n,q,h,v,T,m=guard(scores,g[ca],factor)
                    if factor==1:np.testing.assert_allclose(h,cuts[-1])
                    for label,d,z in [('J',j.iloc[te],x[te]),('L',l,data['L'])]:
                        r=abs(pred(z)-d.yes.to_numpy())
                        for u,group in enumerate(GROUPS):
                            a=r[d.RIDRETH3.to_numpy()==group]
                            results['guard'].append(dict(seed=seed,cycle=label,factor=factor,group=group,ncal=n[u],ntest=len(a),q=q[u],guard=h[u],variance=v[u],T=T,m=m,original=(a<=q[u]).mean(),adjusted=(a<=h[u]).mean(),raised=int(h[u]>q[u]+1e-12)))
                groups=l.RIDRETH3.to_numpy();truth=l.yes.to_numpy()
                cut=cuts[-1,np.searchsorted(GROUPS,groups)]
                for method in ['baseline','mask100','BMXBMI','BMXWAIST','train_median','group_median']:
                    a=l.copy()
                    if method in ['BMXBMI','BMXWAIST']:a[method]=np.nan
                    elif method!='baseline':
                        for col in ['BMXBMI','BMXWAIST']:
                            if method=='mask100':a[col]=np.nan
                            if method=='train_median':a[col]=j.iloc[tr][col].median()
                            if method=='group_median':a[col]=a.RIDRETH3.map(j.iloc[tr].groupby('RIDRETH3')[col].median())
                    prob=pred(transform(a,ref))
                    inc=np.column_stack((prob<=cut,1-prob<=cut));hit=inc[np.arange(len(a)),truth]
                    if method=='baseline':bp=prob;base=inc
                    changed=(inc!=base).any(axis=1)
                    if method not in ['train_median','group_median']:
                        np.testing.assert_allclose([hit.mean(),changed.mean()],stress.loc[(seed,name,method),['coverage','set_changed']].astype(float),atol=1e-8)
                    for group in [-1,*GROUPS]:
                        mask=groups==group if group!=-1 else np.ones(len(l),bool)
                        neg=mask&(truth==0);pos=mask&(truth==1)
                        results['condition'].append(dict(seed=seed,group=group,method=method,prob=prob[mask].mean(),mae=abs(prob-bp)[mask].mean(),changed=changed[mask].mean(),coverage=hit[mask].mean(),neg=hit[neg].mean(),pos=hit[pos].mean(),both=inc[mask].all(1).mean(),auc=roc_auc_score(truth[mask],prob[mask])))
            if exclude:continue
            w,b,pred=fit(x,y,tr,pl)
            stats={k:geometry(x[tr[g[tr]==k]]) for k in GROUPS}
            obs=j[['BMXBMI','BMXWAIST']].notna().to_numpy()
            cnt=0;excess=0
            for i in te[pred(x[te])>.5]:
                active=np.where(obs[i])[0]+1
                s=stats[g[i]]
                sol=linear(x[i],active,w,b,s,False) if len(active) else {}
                if 'relaxed' not in sol:continue
                z=sol['relaxed'];cnt+=1
                radius=next(r for r in (1.,1.5,2.) if distance(z,s)<=r*r+1e-8)
                accepted=None
                for digits in range(2,9):
                    u=x[i]+np.array([float(f'{t:.{digits}f}') for t in z-x[i]])
                    assert not (u[~np.isin(np.arange(len(u)),active)]!=x[i][~np.isin(np.arange(len(u)),active)]).any()
                    p=expit(u@w+b)
                    fail=p>.5+1e-10;outside=distance(u,s)>radius**2+1e-8
                    if digits==3:excess+=int(fail)
                    if digits>=3 and not (fail or outside) and accepted is None:accepted=digits
                    results['precision'].append(dict(seed=seed,places=digits,score=int(fail),outside=int(outside),either=int(fail or outside),max_pp=max(0,100*(p-.5))))
                results['repair'].append(dict(seed=seed,digits=accepted or 0))
            assert cnt==old.loc[seed,'rendered'] and excess==old.loc[seed,'above_after_rounding']
    for key,rows in results.items():
        a=pd.DataFrame(rows)
        if key=='precision':a=a.groupby(['seed','places']).agg(n=('score','size'),score=('score','sum'),outside=('outside','sum'),either=('either','sum'),max_pp=('max_pp','max')).reset_index()
        if key=='repair':a=a.groupby(['seed','digits']).size().reset_index(name='n')
        a.to_csv('revision/'+key+'.csv',index=False)
if __name__=='__main__':main()
