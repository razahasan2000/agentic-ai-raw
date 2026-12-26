"""Frozen LR threshold and drift stress tests. No patient-level exports."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import ks_2samp
from ijmi import fit, geometry, partitions
from temporal import cohort, transform, GROUPS, YEARS


def scores(x, w, b, stats, active):
    # Minimize the linear score over a slice of the group's ellipsoid.
    mu, h, r2 = stats
    block = h[np.ix_(active, active)]
    z = x.copy()
    z[:, active] -= np.linalg.solve(block, ((x-mu) @ h)[:, active].T).T
    radius = r2 * np.array([1., 2.25, 4.]) - np.sum(((z-mu) @ h)*(z-mu), axis=1)[:, None]
    v = w[active] @ np.linalg.solve(block, w[active])
    low = (z @ w+b)[:, None] - np.sqrt(np.maximum(radius, 0)*v)
    return np.where(radius >= 0, low, np.inf)


def run(folder):
    frames = {c: cohort(folder, c) for c in YEARS}
    dev = frames['J']
    y, g = dev.yes.to_numpy(), dev.RIDRETH3.to_numpy()
    rows = []
    for seed in range(20):
        tr, pl, _, te = partitions(y, g, seed)
        ref = dev.iloc[tr[y[tr] == 0]]
        train = transform(dev, ref)
        w, b, predict = fit(train, y, tr, pl)
        geom = {k: geometry(train[tr[g[tr] == k]]) for k in GROUPS}
        for cycle, d in frames.items():
            if cycle == 'J':
                d = d.iloc[te]
            x = transform(d, ref)
            p = predict(x)
            t = d.yes.to_numpy()
            drift = {'ks_'+key: ks_2samp(train[tr, j], x[:, j], method='asymp').statistic
                     for j, key in enumerate(['age','bmi','waist','income','sex'])}
            drift['ks_score'] = ks_2samp(predict(train[tr]), p, method='asymp').statistic
            outside = np.zeros(len(x), bool)
            low = np.full((len(x), 3), np.inf)
            observed = d.BMXBMI.notna().astype(int) + 2*d.BMXWAIST.notna().astype(int)
            for k, stats in geom.items():
                group = d.RIDRETH3.to_numpy() == k
                mu, h, r2 = stats
                v = x[group]-mu
                outside[group] = np.sum((v @ h)*v, axis=1) > r2
                for mask, active in [(1,[1]), (2,[2]), (3,[1,2])]:
                    at = group & (observed.to_numpy() == mask)
                    low[at] = scores(x[at], w, b, stats, active)
            assert np.all(low[:, :-1] >= low[:, 1:])
            for cutoff in [.1, .2, .3, .4, .5]:
                high = p > cutoff
                tp = int(t[high].sum())
                fp = int(high.sum())-tp
                counts = (low[high] <= logit(cutoff)+1e-10).sum(axis=0)
                odds = cutoff/(1-cutoff)
                net = (tp-fp*odds)/len(t)
                assert np.isclose(net, np.mean(high*(t-(1-t)*odds)))
                rows.append(dict(seed=seed,cycle=cycle,threshold=cutoff,n=len(t),
                                 positive=t.sum(),high=high.sum(),tp=tp,fp=fp,
                                 strict=counts[0],radius15=counts[1],relaxed=counts[2],
                                 net=net,net_all=t.mean()-(1-t.mean())*odds,
                                 outside=outside.mean(),**drift))
    result = pd.DataFrame(rows)
    prior = pd.read_csv('results/recourse.csv').query("model=='LR'")
    merged = result.query('threshold==0.5').merge(prior,on=['cycle','seed'],validate='one_to_one')
    assert len(merged) == 80 and len(result) == 400
    for col in ['high','strict','relaxed']:
        np.testing.assert_array_equal(merged[col+'_x'], merged[col+'_y'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('nhanes_cache'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    table = run(args.cache)
    path = Path('results/monitor.csv')
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-9, rtol=1e-8)
        print('All rows reproduced')
    else:
        table.to_csv(path,index=False,float_format='%.10g')
