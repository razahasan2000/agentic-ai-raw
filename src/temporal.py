"""Rebuild the endpoint from CDC XPT files, audit legacy coding and evaluate frozen models."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from ijmi import DATA, fit, partitions, thresholds

YEARS = dict(H=2013, I=2015, J=2017, L=2021)
COLS = ['RIDAGEYR', 'BMXBMI', 'BMXWAIST', 'INDFMPIR']
GROUPS = np.array([1, 2, 3, 4, 6, 7])


def read(folder, cycle, table):
    file = folder / f'{table}_{cycle}.xpt'
    if not file.exists():
        url = f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{YEARS[cycle]}/DataFiles/{file.name}'
        urlretrieve(url, file)
    print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())
    return pd.read_sas(file).set_index('SEQN', verify_integrity=True)


def audit(folder):
    d = pd.read_csv(DATA).set_index('SEQN', verify_integrity=True)
    for table in ['DIQ', 'PAQ', 'SMQ', 'ALQ', 'GHB']:
        d = d.join(read(folder, 'J', table), rsuffix='_raw')
    assert len(d) == 5533
    checks = dict(known_diabetes=d.DIQ010.eq(1) | d.LBXGH.ge(6.5),
                  Current_Smoker=d.SMQ020.eq(1), Former_Smoker=d.SMQ020.eq(2),
                  Current_Drinker=d.ALQ111.eq(1), Vigorous_Activity=d.PAQ605.eq(1),
                  Moderate_Activity=d.PAQ620.eq(1))
    for column, recode in checks.items():
        np.testing.assert_array_equal(d[column], recode)
    print('Composite, yes, extra, unknown, current smoking, missing alcohol',
          d.known_diabetes.sum(), d.DIQ010.eq(1).sum(),
          (d.known_diabetes.eq(1) & d.DIQ010.ne(1)).sum(),
          (~d.DIQ010.isin([1, 2, 3])).sum(), d.SMQ040.isin([1, 2]).sum(),
          d.ALQ111.isna().sum())


def cohort(folder, cycle):
    d = read(folder, cycle, 'DEMO').query('RIDAGEYR >= 18 and RIDSTATR == 2')
    d = d.join(read(folder, cycle, 'DIQ')[['DIQ010']])
    d = d.join(read(folder, cycle, 'BMX')[['BMXBMI', 'BMXWAIST']])
    d = d[d.DIQ010.isin([1, 2, 3])].copy()
    d['yes'] = d.DIQ010.eq(1).astype(int)
    assert d.WTMEC2YR.gt(0).all() and d.RIAGENDR.isin([1, 2]).all()
    np.testing.assert_array_equal(np.unique(d.RIDRETH3), GROUPS)
    return d


def transform(d, ref):
    cols = []
    for k in COLS:
        r = np.sort(ref[k].dropna())
        v = d[k].to_numpy()
        u = np.searchsorted(r, v, side='right') / (len(r) + 1)
        cols.append(np.where(np.isnan(v), 0., ndtri(np.clip(u, .001, .999))))
    return np.column_stack([*cols, d.RIAGENDR.eq(1)])


def model(name, x, y, train, platt, seed):
    if name == 'LR':
        return fit(x, y, train, platt)[2]
    args = dict(n_estimators=100, max_depth=3, learning_rate=.05,
                random_state=seed, n_jobs=1)
    if name == 'XGB':
        clf = XGBClassifier(**args, tree_method='hist')
    else:
        clf = LGBMClassifier(**args, num_leaves=8, verbosity=-1, deterministic=True,
                             force_col_wise=True)
    clf.fit(x[train], y[train])

    def margin(z):
        if name == 'XGB':
            return clf.predict(z, output_margin=True)[:, None]
        return clf.booster_.predict(z, raw_score=True, num_threads=1)[:, None]

    cal = LogisticRegression(max_iter=1000).fit(margin(x[platt]), y[platt])
    return lambda z: cal.predict_proba(margin(z))[:, 1]


def metrics(d, p, q):
    y = d.yes.to_numpy()
    g = d.RIDRETH3.to_numpy()
    w = d.WTMEC2YR.to_numpy()
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    n1 = y.sum()
    auc = roc_auc_score(y, p)
    rank_auc = (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    np.testing.assert_allclose(auc, rank_auc, atol=1e-12)
    result = dict(n=len(y), positives=n1, auc=auc,
                  weighted_auc=roc_auc_score(y, p, sample_weight=w),
                  brier=np.mean((p-y)**2), bias=p.mean()-y.mean())
    for key, cuts in zip(['mondrian', 'guarded'], q[[1, 3]]):
        cut = cuts[np.searchsorted(GROUPS, g)]
        members = np.column_stack([p <= cut, 1-p <= cut])
        hit = members[np.arange(len(y)), y]
        np.testing.assert_array_equal(hit, np.where(y, 1-p, p) <= cut)
        result[key] = hit.mean()
        result[key+'_size'] = members.sum(axis=1).mean()
        result[key+'_worst'] = min(hit[g == v].mean() for v in GROUPS)
    assert result['guarded'] >= result['mondrian']
    return result


def run(folder):
    audit(folder)
    frames = {c: cohort(folder, c) for c in YEARS}
    assert pd.concat(frames.values()).index.is_unique
    dev = frames['J']
    y, g = dev.yes.to_numpy(), dev.RIDRETH3.to_numpy()
    rows = []
    for seed in range(20):
        tr, pl, ca, te = partitions(y, g, seed)
        ref = dev.iloc[tr[y[tr] == 0]]
        designs = {k: transform(frame, ref) for k, frame in frames.items()}
        x = designs['J']
        for name in ['LR', 'XGB', 'LGBM']:
            predict = model(name, x, y, tr, pl, seed)
            pc = predict(x[ca])
            q = thresholds(np.where(y[ca], 1-pc, pc), g[ca], GROUPS)
            for cycle, data in frames.items():
                z = designs[cycle]
                if cycle == 'J':
                    data, z = dev.iloc[te], x[te]
                rows.append(dict(seed=seed, model=name, cycle=cycle,
                                 **metrics(data, predict(z), q)))
    result = pd.DataFrame(rows)
    assert len(result) == 240 and result.groupby(['model','cycle']).size().eq(20).all()
    print(result.groupby(['cycle','model']).mean().round(5).to_string())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('nhanes_cache'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    table = run(args.cache)
    path = Path('results/temporal.csv')
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-9, rtol=1e-8)
        print('All rows reproduced')
    else:
        table.to_csv(path, index=False, float_format='%.10g')
