"""Balanced repeated replication for the August 2021-August 2023 evaluation sample."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.stats import t
from sklearn.metrics import roc_auc_score
from temporal import cohort, transform, model, GROUPS
from ijmi import partitions, thresholds


def weights(d):
    labels, h = np.unique(d.SDMVSTRA, return_inverse=True)
    assert len(labels) == 15 and set(d.SDMVPSU) == {1, 2}
    assert d.groupby('SDMVSTRA').SDMVPSU.nunique().eq(2).all()
    signs = hadamard(16)[:, 1:]
    if np.any(signs.sum(axis=0)) or not np.array_equal(signs.T @ signs, 16*np.eye(15)):
        raise ValueError('Unbalanced replicates')
    w = d.WTMEC2YR.to_numpy()
    reps = w * (1 + signs[:, h] * (2*d.SDMVPSU.to_numpy()-3))
    np.testing.assert_allclose(reps.mean(axis=0), w)
    return np.vstack([w, reps])


def run(folder):
    dev, test = [cohort(folder, code) for code in 'JL']
    y, groups = dev.yes.to_numpy(), dev.RIDRETH3.to_numpy()
    truth, g = test.yes.to_numpy(), test.RIDRETH3.to_numpy()
    weights_all = weights(test)
    norm = weights_all / weights_all.sum(axis=1,keepdims=True)
    prior = pd.read_csv('results/temporal.csv').query("cycle=='L'").set_index(['model','seed'])
    rows = {}
    details = []
    for seed in range(20):
        tr, pl, ca, _ = partitions(y, groups, seed)
        ref = dev.iloc[tr[y[tr] == 0]]
        x, z = transform(dev,ref), transform(test,ref)
        for name in ['LR','XGB','LGBM']:
            pred = model(name,x,y,tr,pl,seed)
            p, pc = pred(z), pred(x[ca])
            q = thresholds(np.where(y[ca],1-pc,pc),groups[ca],GROUPS)
            values = {'auc': np.array([roc_auc_score(truth,p,sample_weight=w) for w in weights_all]),
                      'bias': norm @ (p-truth), 'brier': norm @ (p-truth)**2}
            old = prior.loc[(name,seed)]
            np.testing.assert_allclose(values['auc'][0],old.weighted_auc,atol=1e-9)
            for key, cuts in zip(['mondrian','guarded'], q[[1,3]]):
                cut = cuts[np.searchsorted(GROUPS,g)]
                hit = np.where(truth,1-p,p) <= cut
                size = (p <= cut).astype(int) + (1-p <= cut)
                np.testing.assert_allclose(hit.mean(), old[key], atol=1e-9)
                for group in GROUPS:
                    at = g == group
                    details.append([name,seed,key,int(group),at.sum(),truth[at].sum(),
                                    hit[at].mean(),size[at].mean(),(size[at]==2).mean()])
                assert np.isclose(min(hit[g==k].mean() for k in GROUPS),old[key+'_worst'])
                values[key] = norm @ hit
                values[key+'_size'] = norm @ size
            values['coverage_gain'] = values['guarded']-values['mondrian']
            values['size_cost'] = values['guarded_size']-values['mondrian_size']
            for key, val in values.items():
                rows.setdefault((name,key),[]).append(val)
    for name in ['XGB','LGBM']:
        for key in ['auc','brier']:
            rows[(name+'-LR',key)] = np.subtract(rows[(name,key)],rows[('LR',key)])
    result = []
    for (name,key), arr in rows.items():
        point, *reps = np.mean(arr,axis=0)
        se = np.sqrt(np.mean((np.array(reps)-point)**2))
        delta = t.ppf(.975,15)*se
        result.append([name,key,point,se,point-delta,point+delta])
    groups_table = pd.DataFrame(details, columns=['model','seed','method','group','n','positive','coverage','size','both'])
    groups_table = groups_table.groupby(['model','method','group'],as_index=False)[['n','positive','coverage','size','both']].mean()
    return groups_table, pd.DataFrame(result,columns=['model','metric','estimate','se','low','high'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('nhanes_cache'))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    groups, table = run(args.cache)
    by_group = Path('results/later_groups.csv')
    if args.check:
        pd.testing.assert_frame_equal(groups,pd.read_csv(by_group),check_dtype=False,atol=1e-9,rtol=1e-8)
    else:
        groups.to_csv(by_group,index=False,float_format='%.10g')
    path = Path('results/uncertainty.csv')
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-9,rtol=1e-8)
        print('All survey estimates reproduced')
    else:
        table.to_csv(path,index=False,float_format='%.10g')
