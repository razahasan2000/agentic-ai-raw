"""Independent evidence checks, fixed renderer stress tests and optional local Qwen replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ijmi import geometry, fit, partitions, thresholds
from temporal import cohort, transform, GROUPS
from recourse import linear, distance
from narrative import evidence, validate, render


def check(seed, d, prior, folder):
    y = d.yes.to_numpy()
    groups = d.RIDRETH3.to_numpy()
    train, platt, ca, test = partitions(y, groups, seed)
    x = transform(d, d.iloc[train[y[train] == 0]])
    w, b, predict = fit(x, y, train, platt)
    score = expit(x @ w + b)
    np.testing.assert_allclose(score, predict(x), atol=1e-12)
    cuts = thresholds(abs(score[ca]-y[ca]), groups[ca], GROUPS)[-1]
    lookup = dict(zip(GROUPS, cuts))
    stats = {k:geometry(x[train[groups[train]==k]]) for k in GROUPS}
    cases = test[score[test] > .5]
    records, strict, both, abstain, missing, rounding_above = [], 0, 0, 0, 0, 0
    excess = []
    for i in cases:
        group = groups[i]
        allowed = np.where(np.isfinite(d[['BMXBMI','BMXWAIST']].iloc[i].to_numpy()))[0]+1
        solutions = linear(x[i], allowed, w, b, stats[group], True) if len(allowed) else {}
        if 'relaxed' not in solutions:
            abstain += 1
            continue
        z = solutions['relaxed']
        assert np.array_equal(np.delete(z, allowed),np.delete(x[i],allowed))
        r = 1. if 'strict' in solutions else (1.5 if distance(z,stats[group]) <= 2.25+1e-8 else 2.)
        assert distance(z,stats[group]) <= r*r+1e-8
        strict += int(r==1.)
        labels = ''.join(str(k) for k in (0,1) if abs(score[i]-k)<=lookup[group]) or 'empty'
        both += int(labels=='01')
        missing += int(len(allowed)<2)
        final = expit(z @ w + b)
        assert final <= .5+1e-10
        row = [format(score[i]*100,'.2f'), labels, format(final*100,'.2f')]
        rounded = x[i].copy()
        for j in (1,2):
            row.append(format(z[j]-x[i,j],'+.3f') if j in allowed else 'NA')
            if j in allowed:
                rounded[j] += float(row[-1])
        row.append(format(r,'.1f'))
        excess.append(100 * max(0., expit(rounded @ w + b) - .5))
        rounding_above += int(expit(rounded @ w + b) > .5+1e-10)
        assert validate('|'.join(row),row)
        for j in range(6):
            mutated = row.copy()
            mutated[j] = '0' if row[j]!='0' else '1'
            assert not validate('|'.join(mutated),row)
        assert not validate('|'.join(row[:-1]),row)
        assert not validate('|'.join(row)+'|0',row)
        assert 'no treatment advice' in render(row)
        records.append(row)
    assert len(cases)==prior.high and len(records)==prior.relaxed and strict==prior.strict
    if seed == 3:
        assert records == evidence(folder)
    return dict(seed=seed,high=len(cases),rendered=len(records),abstained=abstain,
                strict=strict,both_labels=both,missing_coordinate=missing,
                above_after_rounding=rounding_above,max_excess_pp=max(excess,default=0)), records


def replay(log, rows, name):
    raw = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(raw)==len(rows)
    counts = [0,0,0]
    for attempts, reference in zip(raw, rows):
        matches = [tuple(map(str.strip,a.split('|'))) == tuple(reference) for a in attempts]
        assert len(matches)==(1 if matches[0] else 2)
        counts[0 if matches[0] else 1 if matches[-1] else 2] += 1
    expected = pd.read_csv(f'results/qwen_{name}.csv').iloc[0]
    assert counts==[expected['first'],expected.retry,expected.fallback]
    print(name, counts)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('nhanes_cache'))
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--small-log',type=Path)
    parser.add_argument('--large-log',type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    data = cohort(args.cache,'J')
    prior = pd.read_csv('results/recourse.csv').query("cycle=='J' and model=='LR'").set_index('seed')
    out = []
    for seed in range(20):
        summary, rows = check(seed,data,prior.loc[seed],args.cache)
        out.append(summary)
        if seed==3:
            for name, log in [('1.5B',args.small_log),('7B',args.large_log)]:
                if log:
                    replay(log,rows,name)
    df = pd.DataFrame(out)
    path = Path('results/narrative_checks.csv')
    if args.check:
        pd.testing.assert_frame_equal(df,pd.read_csv(path))
    else:
        df.to_csv(path,index=False)
    print(df.sum())
