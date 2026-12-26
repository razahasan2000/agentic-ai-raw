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
    tr,pl,ca,te=partitions(y,g,0)
    ref=j.iloc[tr[y[tr]==0]]
    x=transform(j,ref)
    take=[0,1,4]
    predict=model('LR',x[:,take],y,tr,pl,0)
    pc=predict(x[ca][:,take])
    scores=np.where(y[ca],1-pc,pc)
    labels=[1,3,4,6,7]
    cuts=thresholds(scores,j.group.to_numpy()[ca],labels)
    p=predict(transform(d,ref)[:,take])
    alpha,beta=recal(d.yes.to_numpy()[adapt],p[adapt],np.ones(len(adapt)))
    assert beta>0
    print('adaptation coefficients',alpha,beta)
    rows=[];bins=[];details=[];variance=[];decisions=[];profiles=[]
    def evaluate(name,f,pr,sets=True):
        truth=f.yes.to_numpy()
        w=(f._LLCPWT if '_LLCPWT' in f else f.WTMEC2YR).to_numpy()
        profiles.append([name,len(f),truth.sum(),f.RIDAGEYR.mean(),f.RIAGENDR.eq(1).mean(),f.BMXBMI.isna().sum()])
        guard=None
        if sets:
            for method,qs in zip(['mondrian','guarded'],cuts[[1,3]]):
                q=f.group.map(dict(zip(labels,qs))).fillna(cuts[0,0]).to_numpy()
                inc=np.column_stack([pr<=q,1-pr<=q])
                ok=inc[np.arange(len(f)),truth]
                assert np.array_equal(ok,np.where(truth,1-pr,pr)<=q)
                if method=='guarded':
                    assert (inc>=base).all()
                    guard=ok
                else:
                    base=inc
                for k in [-1,*sorted(f.group.unique())]:
                    mask=np.ones(len(f),bool) if k==-1 else f.group.to_numpy()==k
                    details.append([name,method,k,mask.sum(),truth[mask].sum(),ok[mask].mean(),inc[mask].sum(1).mean(),np.average(ok[mask],weights=w[mask])])
        for weighted,wt in enumerate([np.ones(len(f)),w]):
            avg=lambda a: np.average(a,weights=wt)
            if sets or name=='Adapted':
                for t in [.1,.2,.3,.4,.5]:
                    benefit=truth-(1-truth)*t/(1-t)
                    decisions.append([name,weighted,t,avg(pr>t),avg((pr>t)*benefit),avg(benefit)])
            rows.append([name,weighted,len(f),avg(truth),avg(pr),roc_auc_score(truth,pr,sample_weight=wt),
                average_precision_score(truth,pr,sample_weight=wt),avg((pr-truth)**2),*recal(truth,pr,wt)])
        for b in np.unique(np.floor(pr*10)):
            mask=np.floor(pr*10)==b
            bins.append([name,int(b),mask.sum(),pr[mask].mean(),truth[mask].mean()])
        if name=='BRFSS':
            pt,v=linear(f,truth,pr,w,guard)
            # Domain estimation with zero influence outside the held-out subset.
            strata=r.groupby(['_STATE','_STSTR'],dropna=False)
            assert not r[['_STATE','_STSTR']].isna().any().any()
            full=v.reindex(r.index,fill_value=0)
            by=full.groupby([r._STATE,r._STSTR])
            counts=strata.size()
            print('singleton strata',sum(counts==1))
            # Centre singletons at zero (grand mean of the influence).
            var=by.var().mul(counts,axis=0)
            var.loc[counts==1]=by.sum().loc[counts==1]**2
            assert var.notna().all().all()
            se=np.sqrt(var.sum())
            for k,m in pt.items():
                variance.append([k,m,se[k],m-1.96*se[k],m+1.96*se[k]])
    evaluate('J',j.iloc[te],predict(x[te][:,take]))
    evaluate('L',l,predict(transform(l,ref)[:,take]))
    evaluate('BRFSS',e,p[test])
    evaluate('Adapted',e,expit(alpha+beta*logit(p[test])),False)
    np.testing.assert_allclose(rows[4][5:7],rows[6][5:7])
    previous=pd.read_csv('results/temporal.csv').query("cycle=='L'")
    for name in ['LR','XGB','LGBM']:
        for seed in range(20):
            tr,pl,ca,te=partitions(y,g,seed)
            ref=j.iloc[tr[y[tr]==0]]
            pred=model(name,transform(j,ref),y,tr,pl,seed)(transform(l,ref))
            np.testing.assert_allclose(roc_auc_score(l.yes,pred),previous.query('model==@name and seed==@seed').auc.item(),atol=1e-9)
            evaluate(name+str(seed),l,pred,False)
    return {k:pd.DataFrame(a,columns=h.split()) for k,a,h in [
        ('decision',decisions,'sample weighted threshold flagged net all'),
        ('scores',rows,'sample weighted n observed predicted auc ap brier intercept slope'),
        ('bins',bins,'sample bin n predicted observed'),
        ('groups',details,'sample method group n positive coverage size weighted_coverage'),
        ('intervals',variance,'metric estimate se low high'),
        ('profile',profiles[:3],'sample n positive age_mean male_fraction bmi_missing')]}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--xpt',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for k,a in run(args.cache,args.xpt).items():
        dest=Path('results')/('transport_'+k+'.csv')
        if args.check:
            pd.testing.assert_frame_equal(pd.read_csv(dest),a,rtol=1e-8,atol=1e-10,check_dtype=False)
        else:
            a.to_csv(dest,index=False,float_format='%.12g')
    print('All transport tables checked' if args.check else 'Tables generated')
