"""Reproduce all rows and cross-check returned solutions with SciPy SLSQP."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ijmi import DATA, features, partitions, quantile, run


def check_solution(x, z, tier, radius, w, b, stats, observed):
    mu, precision, r2 = stats
    assert w @ z + b < 1e-8
    allowed = [i for i in range(1, (1, 3, 5)[tier - 1]) if observed[i]]
    assert all(x[j] == z[j] for j in range(7) if j not in allowed)
    optimum = np.linalg.norm(z - x)
    for state in product(*[range(int(v), 2) for v in x[7:]]):
        start = x.copy()
        start[7:] = state
        if np.linalg.norm(start - x) > optimum + 1e-8:
            continue

        def constraints(u):
            point = start.copy()
            point[allowed] += u
            v = point - mu
            return np.array([-w @ point - b, r2 * radius**2 - v @ precision @ v])

        if not allowed:
            if min(constraints([])) >= -1e-9:
                assert np.linalg.norm(start - x) >= optimum - 1e-7
            continue
        sol = minimize(lambda u: u @ u, np.zeros(len(allowed)), method='SLSQP',
                       constraints={'type': 'ineq', 'fun': constraints},
                       options={'ftol': 1e-10, 'maxiter': 150})
        selected = np.array_equal(start[7:], z[7:])
        if selected:
            assert min(constraints(sol.x)) >= -1e-6
            np.testing.assert_allclose(sol.x, z[allowed] - x[allowed], atol=2e-5)
        if min(constraints(sol.x)) >= -1e-7:
            assert sol.fun + np.sum((start - x)**2) >= optimum**2 - 1e-5


if __name__ == '__main__':
    assert quantile(np.arange(10) / 10) == .9
    assert quantile(np.arange(8) / 10) == 1.
    d = pd.read_csv(DATA)
    y = d.known_diabetes.to_numpy()
    tr, _, _, te = partitions(y, d.Race_Ethnicity.to_numpy(), 0)
    changed = y.copy()
    changed[te] = 1 - changed[te]
    np.testing.assert_array_equal(features(d, y, tr), features(d, changed, tr))
    expected = pd.read_csv('results/ijmi_internal.csv')
    actual = run(check_solution)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-9)
    print('Verified all rows and checked', actual.reached.sum(), 'returned solutions')
