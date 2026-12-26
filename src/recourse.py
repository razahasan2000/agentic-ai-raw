"""Temporal score perturbations and held-out permutation importance."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from ijmi import geometry, project, fit, partitions
from temporal import cohort, transform, model, GROUPS, YEARS


def distance(x, stats):
    mu, h, r2 = stats
    v = x - mu
    return np.sum((v @ h) * v, axis=-1) / r2


def linear(x, active, w, b, stats, check):
    a = w[active]
    if not a.any():
        return {}
    base = x.copy()
    base[active] -= a * ((w @ x + b) / (a @ a))
    result = {'plain': base}
    if distance(base, stats) <= 1:
        result['filter'] = base
    # Independent feasibility bound: minimize distance over the target halfspace.
    mu, h, r2 = stats
    block = h[np.ix_(active, active)]
    u = np.linalg.solve(block, (h @ (mu-x))[active])
    normal = np.linalg.solve(block, a)
    u -= normal * (max(0, w @ x + b + a @ u) / (a @ normal))
    closest = x.copy()
    closest[active] += u
    assert w @ closest + b <= 1e-8
    for radius in (1., 1.5, 2.):
        if distance(closest, stats) > radius**2 + 1e-9:
            continue
        z = project(x, w, b, active, mu, h, r2 * radius**2)
        assert z is not None and distance(z, stats) <= radius**2 + 1e-8
        assert np.linalg.norm(z-x) + 1e-8 >= np.linalg.norm(base-x)
        if check and distance(base, stats) > radius**2:
            def constraints(delta):
                v = x.copy()
                v[active] += delta
                return [-w @ v - b, radius**2 - distance(v, stats)]

            opt = minimize(lambda v: v @ v, (base-x)[active], method='SLSQP',
                           constraints={'type': 'ineq', 'fun': constraints},
                           options={'ftol': 1e-11, 'maxiter': 200})
            assert min(constraints(opt.x)) > -1e-6
            np.testing.assert_allclose(opt.x, (z-x)[active], atol=1e-4)
        if radius == 1:
            result['strict'] = z
        result['relaxed'] = z
        break
    return result


def observed_pair(x, pairs, stats, predict):
    candidates = np.tile(x, (len(pairs), 1))
    candidates[:, 1:3] = pairs
    candidates = candidates[distance(candidates, stats) <= 1]
    if not len(candidates):
        return None
    candidates = candidates[predict(candidates) <= .5]
    if len(candidates):
        return candidates[np.argmin(np.linalg.norm(candidates-x, axis=1))]
    return None


def evaluate(d, x, predict, geom, pairs, wb, check):
    p = predict(x)
    high = np.flatnonzero(p > .5)
    obs = d[['BMXBMI', 'BMXWAIST']].notna().to_numpy()
    y = d.yes.to_numpy()
    row = dict(n=len(d), auc=roc_auc_score(y, p), high=len(high),
               complete=obs[high].all(axis=1).sum())
    for key, cols in [('age', [0]), ('body', [1, 2]), ('income', [3]), ('sex', [4])]:
        rng = np.random.default_rng(312)
        loss = []
        for _ in range(5):
            v = x.copy()
            v[:, cols] = x[rng.permutation(len(x))][:, cols]
            loss.append(row['auc'] - roc_auc_score(y, predict(v)))
        row['drop_' + key] = np.mean(loss)
    methods = ['pair'] if wb is None else ['pair', 'plain', 'filter', 'strict', 'relaxed']
    found = {k: [] for k in methods}
    for i in high:
        g = d.RIDRETH3.iat[i]
        stats = geom[g]
        active = np.flatnonzero(obs[i]) + 1
        answers = {}
        if len(active) == 2:
            pair = observed_pair(x[i], pairs[g], stats, predict)
            if pair is not None:
                answers['pair'] = pair
        if wb is not None and len(active):
            answers.update(linear(x[i], active, *wb, stats, check))
            if 'pair' in answers:
                assert 'strict' in answers
                assert np.linalg.norm(answers['strict']-x[i]) <= np.linalg.norm(pair-x[i])+1e-8
        for key, z in answers.items():
            assert np.array_equal(np.delete(z, active), np.delete(x[i], active))
            if key != 'plain':
                assert distance(z, stats) <= (4 if key == 'relaxed' else 1) + 1e-8
            found[key].append((i, z))
    for key, entries in found.items():
        row[key] = len(entries)
        row[key+'_norm_sum'] = 0.
        if entries:
            indices, values = zip(*entries)
            z = np.array(values)
            assert np.all(predict(z) <= .5 + 1e-10)
            row[key+'_norm_sum'] = np.linalg.norm(z-x[list(indices)], axis=1).sum()
    if wb is not None:
        assert row['filter'] <= row['strict'] <= row['relaxed'] <= row['plain'] <= len(high)
    return row


def run(folder, check):
    frames = {c: cohort(folder, c) for c in YEARS}
    dev = frames['J']
    y, g = dev.yes.to_numpy(), dev.RIDRETH3.to_numpy()
    complete = dev[['BMXBMI', 'BMXWAIST']].notna().all(axis=1).to_numpy()
    rows = []
    for seed in range(20):
        tr, pl, _, te = partitions(y, g, seed)
        ref = dev.iloc[tr[y[tr] == 0]]
        designs = {c: transform(d, ref) for c, d in frames.items()}
        x = designs['J']
        geom = {k: geometry(x[tr[g[tr] == k]]) for k in GROUPS}
        pairs = {k: x[tr[(g[tr] == k) & complete[tr]], 1:3] for k in GROUPS}
        for name in ['LR', 'XGB', 'LGBM']:
            wb = None
            if name == 'LR':
                w, b, predict = fit(x, y, tr, pl)
                wb = (w, b)
            else:
                predict = model(name, x, y, tr, pl, seed)
            for c, d in frames.items():
                z = designs[c]
                if c == 'J':
                    d, z = d.iloc[te], z[te]
                rows.append(dict(seed=seed, model=name, cycle=c,
                                 **evaluate(d, z, predict, geom, pairs, wb, check)))
        print('Finished seed', seed, flush=True)
    table = pd.DataFrame(rows)
    previous = pd.read_csv('results/temporal.csv')
    joined = table.merge(previous, on=['seed','model','cycle'], validate='one_to_one')
    assert len(joined) == len(table) == len(previous) == 240
    np.testing.assert_allclose(joined.auc_x, joined.auc_y, atol=1e-9)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('nhanes_cache'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    table = run(args.cache, args.check)
    path = Path('results/recourse.csv')
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), check_dtype=False,
                                      atol=1e-9, rtol=1e-8)
        print('All rows reproduced')
    else:
        table.to_csv(path, index=False, float_format='%.10g')
