"""Internal NHANES analysis. Run from the repository root with python src/ijmi.py."""
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, ndtri
from scipy.stats import gaussian_kde
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

DATA = Path("data/nhanes_diabetes_cohort.csv")
CONT = ["RIDAGEYR", "BMI", "Waist_cm", "SBP", "DBP", "INDFMPIR"]
ACT = ["Vigorous_Activity", "Moderate_Activity"]
EXTRA = ["Current_Smoker", "Former_Smoker", "Current_Drinker"]
METHODS = ["pooled", "mondrian", "eb", "guarded"]


def partitions(y, groups, seed):
    strata = pd.Series(groups).astype(str) + y.astype(str)

    def split(ids, size):
        sampler = StratifiedShuffleSplit(n_splits=1, test_size=size, random_state=seed)
        a, b = next(sampler.split(ids, strata.iloc[ids]))
        return ids[a], ids[b]

    dev, test = split(np.arange(len(y)), .2)
    train, val = split(dev, .375)
    platt, conf = split(val, .5)
    assert np.array_equal(np.sort(np.r_[train, platt, conf, test]), np.arange(len(y)))
    return train, platt, conf, test


def features(d, y, train):
    cols = []
    for name in CONT:
        v = d[name].to_numpy()
        ref = np.sort(v[train[y[train] == 0]])
        ref = ref[np.isfinite(ref)]
        assert len(ref)
        u = np.searchsorted(ref, v, side="right") / (1 + len(ref))
        cols.append(np.where(np.isnan(v), 0, ndtri(np.clip(u, .001, .999))))
    return np.column_stack([*cols, d.Gender == "Male", d[ACT + EXTRA]]).astype(float)


def fit(x, y, train, platt):
    scaler = StandardScaler().fit(x[train])
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(
        scaler.transform(x[train]), y[train])

    def score(z):
        return lr.decision_function(scaler.transform(z))[:, None]

    cal = LogisticRegression(max_iter=1000).fit(score(x[platt]), y[platt])
    w = cal.coef_[0, 0] * lr.coef_[0] / scaler.scale_
    b = cal.intercept_[0] + cal.coef_[0, 0] * lr.intercept_[0] - w @ scaler.mean_
    return w, b, lambda z: cal.predict_proba(score(z))[:, 1]


def quantile(a):
    k = int(np.ceil(.9 * (len(a) + 1)))
    return np.sort(a)[k - 1] if k <= len(a) else 1.


def thresholds(scores, groups, labels):
    raw, var = [], []
    for label in labels:
        a = scores[groups == label]
        q = quantile(a)
        raw.append(q)
        density = gaussian_kde(a)(q)[0] if len(np.unique(a)) > 1 else 0.
        var.append(.09 / (max(len(a), 1) * max(density, 1e-6)**2))
    raw, var = np.array(raw), np.array(var)
    tau = max(0., raw.var(ddof=1) - var.mean())
    center = np.average(raw, weights=1 / (tau + var))
    eb = (tau * raw + var * center) / (tau + var)
    return np.array([np.full(len(labels), quantile(scores)), raw, eb, np.maximum(raw, eb)])


def geometry(x):
    mu = x.mean(axis=0)
    precision = LedoitWolf().fit(x).precision_
    distances = np.sum(((x - mu) @ precision) * (x - mu), axis=1)
    return mu, precision, np.percentile(distances, 90)


def project(z, w, b, active, mu, precision, limit):
    """Minimum norm shift in an ellipsoid slice intersected with a halfspace."""
    a = w[active]
    c = -(w @ z + b)
    h = precision[np.ix_(active, active)]
    g = (precision @ (z - mu))[active]

    def candidate(lam):
        # Minimize norm plus lam times distance subject to the logit bound.
        mat = np.eye(len(a)) + lam * h
        u = np.linalg.solve(mat, -lam * g)
        if a @ u > c:
            v = np.linalg.solve(mat, a)
            u -= v * ((a @ u - c) / (a @ v))
        out = z.copy()
        out[active] += u
        return out

    def residual(lam):
        v = candidate(lam) - mu
        return v @ precision @ v - limit

    if not a.any() and c < 0:
        return None
    if residual(0) <= 0:
        return candidate(0)
    hi = 1.
    while residual(hi) > 0:
        hi *= 2
        if hi > 1e10:
            return None
    return candidate(brentq(residual, 0, hi, xtol=1e-14))


def search(x, w, b, geom, observed):
    mu, precision, r2 = geom
    # Explore activity initiation only. Smoking and drinking are excluded.
    options = list(product(*[range(int(value), 2) for value in x[7:9]]))
    for tier, indices in enumerate([[], [1, 2], [1, 2, 3, 4]], 1):
        active = [j for j in indices if observed[j]]
        for radius in (1., 1.5, 2.):
            limit = r2 * radius**2
            feasible = []
            for state in options:
                z = x.copy()
                z[7:9] = state
                if active:
                    z = project(z, w, b, active, mu, precision, limit)
                if z is None or expit(z @ w + b) > .5 + 1e-10:
                    continue
                if (z - mu) @ precision @ (z - mu) <= limit + 1e-8:
                    feasible.append(z)
            if feasible:
                return min(feasible, key=lambda z: np.linalg.norm(z - x)), tier, radius
    return None, 0, 0


def evaluate(d, seed, verify=None):
    y = d.known_diabetes.to_numpy()
    group = d.Race_Ethnicity.to_numpy()
    labels, codes = np.unique(group, return_inverse=True)
    train, platt, conf, test = partitions(y, group, seed)
    all_x = features(d, y, train)
    x = all_x[:, :9]
    w, b, predict = fit(x, y, train, platt)
    p = predict(x)
    np.testing.assert_allclose(p, expit(x @ w + b), atol=1e-12)
    scores = np.where(y == 1, 1 - p, p)
    thresholds_by_group = thresholds(scores[conf], group[conf], labels)
    t, pred = y[test], p[test]
    row = dict(seed=seed, auc=roc_auc_score(t, pred), ap=average_precision_score(t, pred),
               brier=np.mean((t - pred)**2), test_n=len(t))
    for name, design in [('original', all_x), ('no_activity', x[:, :7])]:
        other = fit(design, y, train, platt)[2]
        row[name + '_auc'] = roc_auc_score(t, other(design[test]))
    lab = d.HbA1c.to_numpy()[test]
    ok = np.isfinite(lab)
    row['lab_n'] = ok.sum()
    row['hba1c_proxy_auc'] = roc_auc_score(lab[ok] >= 6.5, pred[ok])
    for cutoff in (.1, .2, .3, .5):
        weight = np.where(t == 1, 1., -cutoff / (1 - cutoff))
        row[f'net_{cutoff}'] = np.mean(weight * (pred >= cutoff))
        row[f'all_{cutoff}'] = weight.mean()
    for name, q in zip(METHODS, thresholds_by_group):
        cut = q[codes[test]]
        hit = scores[test] <= cut
        sizes = (pred <= cut).astype(int) + (1 - pred <= cut)
        cov = []
        for label in labels:
            cov.append(hit[group[test] == label].mean())
            row[f'{name}_{label}'] = cov[-1]
        row[name + '_coverage'] = hit.mean()
        row[name + '_worst'] = min(cov)
        row[name + '_gap'] = np.ptp(cov)
        row[name + '_size'] = sizes.mean()
        row[name + '_singleton'] = (sizes == 1).mean()
    assert row['guarded_coverage'] >= row['mondrian_coverage']
    geom = {g: geometry(x[train[group[train] == g]]) for g in labels}
    observed = d[CONT].notna().to_numpy()
    high = test[pred > .5]
    changes, cases = [], []
    for i in high:
        stats = geom[group[i]]
        z, tier, radius = search(x[i], w, b, stats, observed[i])
        if z is None:
            continue
        mu, precision, r2 = stats
        assert (z - mu) @ precision @ (z - mu) <= radius**2 * r2 + 1e-8
        assert np.array_equal(z[[0, 5, 6]], x[i, [0, 5, 6]])
        assert np.all(z[7:] >= x[i, 7:]) and np.isin(z[7:], [0, 1]).all()
        assert np.all(z[:6][~observed[i]] == x[i, :6][~observed[i]])
        if verify:
            verify(x[i], z, tier, radius, w, b, stats, observed[i])
        changes.append(z)
        cases.append((tier, radius, np.linalg.norm(z - x[i])))
    assert changes and np.all(predict(np.array(changes)) <= .5 + 1e-10)
    tiers, radii, norms = np.array(cases).T
    row.update(high=len(high), reached=len(cases), reach=len(cases)/len(high),
               strict_returned=sum(radii == 1), mean_norm=norms.mean())
    for tier in (1, 2, 3):
        row[f'tier{tier}'] = sum(tiers == tier)
    return row, (t, pred)


def run(verify=None):
    d = pd.read_csv(DATA)
    assert d.SEQN.is_unique and d.known_diabetes.isin([0, 1]).all()
    assert d.Gender.isin(['Male', 'Female']).all() and d.Race_Ethnicity.notna().all()
    assert d[ACT + EXTRA].isin([0, 1]).all().all()
    rows = []
    for seed in range(20):
        row, (y, p) = evaluate(d, seed, verify)
        rows.append(row)
        if seed == 0:
            rng = np.random.default_rng(179)
            boot = []
            for _ in range(2000):
                i = rng.integers(len(y), size=len(y))
                boot.append(roc_auc_score(y[i], p[i]))
            print('Seed 0 AUC and conditional bootstrap interval', row['auc'],
                  np.percentile(boot, [2.5, 97.5]))
    result = pd.DataFrame(rows)
    print(result.mean().to_string())
    print('Input SHA256', hashlib.sha256(DATA.read_bytes()).hexdigest())
    return result


if __name__ == '__main__':
    run().to_csv('results/ijmi_internal.csv', index=False, float_format='%.10g')
