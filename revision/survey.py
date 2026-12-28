"""Independent survey transport. See TRANSPORT.md for data sources."""
from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
import pyreadstat
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score
from temporal import cohort, transform, model, GROUPS
from ijmi import partitions, thresholds

def recal(y,p,w):
    z=np.column_stack([np.ones(len(y)),logit(np.clip(p,1e-10,1-1e-10))])
    b=np.array([0.,1.])
    for _ in range(40):
        q=expit(z@b)
        delta=np.linalg.solve((z.T*(w*q*(1-q)))@z,z.T@(w*(y-q)))
        b+=delta
        if max(abs(delta))<1e-9:
            return b
    raise ValueError("Calibration failed")

def linear(d,y,p,w,covered):
    # Weighted AUC influence using exact tied-score groups.
    j=np.unique(p,return_inverse=True)[1]
    def mid(a):
        mass=np.bincount(j,weights=a)/a.sum()
        return (mass.cumsum()-.5*mass)[j]
    pos,neg=w*y,w*(1-y)
    a,b=mid(neg),1-mid(pos)
    auc=pos@a/pos.sum()
    np.testing.assert_allclose(auc,roc_auc_score(y,p,sample_weight=w))
    np.testing.assert_allclose(auc,neg@b/neg.sum())
    v={'auc':pos*(a-auc)/pos.sum()+neg*(b-auc)/neg.sum()}
    point={'auc':auc}
    for name,x in [('brier',(y-p)**2),('guard',covered),('bias',p-y)]:
        point[name]=np.average(x,weights=w)
        v[name]=w*(x-point[name])/w.sum()
    return point,pd.DataFrame(v,index=d.index)

def run(folder,path):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='3d3bf8ef5195bde227828ddc4c90745b76e8b304f8f5b9a043b6d99895fd1615'
    raw,_=pyreadstat.read_xport(str(path),encoding='latin1',usecols=
        'DIABETE4 _AGE80 _BMI5 _SEX _RACE _LLCPWT _STSTR _PSU _STATE'.split())
    assert len(raw)==433323 and not raw.duplicated(['_STATE','_PSU']).any()
    assert raw.DIABETE4.eq(1).sum()==59786
    r=raw[raw._STATE<=56]
    d=r[r.DIABETE4.isin([1,2,3,4])].copy()
    d['RIDAGEYR']=d._AGE80
    d['BMXBMI']=d._BMI5/100
    d['RIAGENDR']=d._SEX
    d['BMXWAIST']=d['INDFMPIR']=np.nan
    d['yes']=d.DIABETE4.eq(1).astype(int)
    d['group']=d._RACE.map({1:3,2:4,3:7,4:6,5:7,6:7,7:7,8:1}).fillna(0).astype(int)
    assert d._AGE80.between(18,80).all() and d._SEX.isin([1,2]).all() and d._LLCPWT.gt(0).all()
    split=np.random.default_rng(2023).permutation(len(d))
    adapt,test=np.split(split,[len(d)//5])
    assert not np.intersect1d(adapt,test).size
    e=d.iloc[test]
    print('all, geography, eligible, adapt, evaluation',len(raw),len(r),len(d),len(adapt),len(test))
    j,l=[cohort(folder,k) for k in 'JL']
    for frame in (j,l):
        frame['group']=frame.RIDRETH3.replace({2:1}).astype(int)
    y,g=j.yes.to_numpy(),j.RIDRETH3.to_numpy()
    rows=[]; groups=[]; bins=[]
    for seed in range(20):
        tr,pl,ca,te=partitions(y,g,seed)
        ref=j.iloc[tr[y[tr]==0]]
        x=transform(j,ref)[:,[0,1,4]]
        predict=model('LR',x,y,tr,pl,seed)
        pc=predict(x[ca])
        labels=[1,3,4,6,7]
        cuts=thresholds(abs(y[ca]-pc),j.group.to_numpy()[ca],labels)
        p=predict(transform(d,ref)[:,[0,1,4]])
        alpha,beta=recal(d.yes.to_numpy()[adapt],p[adapt],np.ones(len(adapt)))
        assert beta>0
        pr=p[test];truth=e.yes.to_numpy()
        for method,qs in zip(['M','G'],cuts[[1,3]]):
            q=e.group.map(dict(zip(labels,qs))).fillna(cuts[0,0]).to_numpy()
            ok=abs(pr-truth)<=q
            size=(pr<=q).astype(int)+(1-pr<=q)
            if method=='G':assert (ok>=prev).all()
            prev=ok
            for k in [-1,*sorted(e.group.unique())]:
                mask=np.ones(len(e),bool) if k==-1 else e.group.to_numpy()==k
                groups.append([seed,method,k,mask.sum(),ok[mask].mean(),size[mask].mean()])
        for name,v in [('BRFSS',pr),('Adapted',expit(alpha+beta*logit(pr)))]:
            for weighted,wt in enumerate([np.ones(len(v)),e._LLCPWT.to_numpy()]):
                avg=lambda z: np.average(z,weights=wt)
                auc=roc_auc_score(truth,v,sample_weight=wt)
                rows.append([seed,name,weighted,auc,average_precision_score(truth,v,sample_weight=wt),avg((truth-v)**2),avg(v-truth),*recal(truth,v,wt)])
            if seed==0:
                for kind,ids in [('width',np.floor(v*10)),('quantile',pd.qcut(v,10,labels=False,duplicates='drop'))]:
                    for k in np.unique(ids):
                        a=ids==k;n=a.sum();s=truth[a].sum();mean=s/n;z=1.96
                        m=(mean+z*z/(2*n))/(1+z*z/n)
                        u=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/(1+z*z/n)
                        bins.append([name,kind,k,n,s,v[a].mean(),mean,max(0,m-u),min(1,m+u)])
        print('fit',seed,flush=True)
    t=pd.DataFrame(rows,columns='seed sample weighted auc ap brier bias intercept slope'.split())
    old=pd.read_csv('results/transport_scores.csv')
    for name in ['BRFSS','Adapted']:
        z=old[old['sample']==name]
        a=t[(t['sample']==name)&(t.seed==0)]
        for col in ['auc','ap','brier','intercept','slope']:
            np.testing.assert_allclose(z[col],a[col],atol=1e-8)
    np.testing.assert_allclose(t.auc.to_numpy().reshape(-1,4)[:,:2],t.auc.to_numpy().reshape(-1,4)[:,2:])
    t.to_csv('revision/transfer.csv',index=False)
    pd.DataFrame(groups,columns='seed method group n coverage size'.split()).to_csv('revision/transfer_groups.csv',index=False)
    pd.DataFrame(bins,columns='model type bin n events predicted observed low high'.split()).to_csv('revision/bins.csv',index=False)
if __name__=='__main__':
    import os
    run(Path(os.environ['CACHE']),Path(os.environ['BRFSS']))
