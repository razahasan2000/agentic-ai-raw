"""Check the IJMI paper against aggregate records. Run from repository root."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def read(name):
    return pd.read_csv(Path("revision") / (name + ".csv"))

def check():
    with ZipFile("IJMI_Analysis.zip") as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name not in {"README.md", "results/coverage.pdf", "results/thresholds.pdf"}:
                assert Path(name).read_bytes() == z.read(name), name
    g = read("guard").query("cycle == 'L'")
    assert len(g) == 360
    assert (g.adjusted >= g.original).all()
    for factor, count in [(0.5, 18), (1, 20), (2, 20)]:
        h = g[g.factor == factor].drop_duplicates("seed")
        assert len(h) == 20 and h["T"].eq(0).sum() == count
    h = g[g.factor == 1]
    np.testing.assert_allclose(h.guard, np.maximum(h.q, h.m))
    assert [h[h.group == k].raised.sum() for k in [3, 4]] == [20, 8]
    e = read("excluded").query("cycle == 'L' and model == 'XGB'")
    assert len(e) == 20
    np.testing.assert_allclose([e.auc.mean(), e.guarded.mean()], [.7646, .9254], atol=.00005)
    u = read("transfer_groups")
    for group, expected in [(-1, [89.82, 91.39]), (4, [86.59, 86.84])]:
        p = u[u.group == group].pivot(index="seed", columns="method", values="coverage")
        assert len(p) == 20 and (p.G >= p.M).all()
        np.testing.assert_allclose(p[["M","G"]].mean()*100, expected, atol=.005)
    s = read("condition").query("group == 6").groupby("method").coverage.mean()
    np.testing.assert_allclose(s[["baseline","mask100"]]*100, [92.35,94.96], atol=.005)
    r = read("precision").groupby("places").sum()
    assert list(r.loc[3, ["n","score","outside","either"]]) == [717,350,109,428]
    assert r.loc[8,"score"] == 302
    a = read("repair")
    assert a.n.sum() == 717 and a[a.digits == 0].n.sum() == 51
    t = read("replication")
    assert t[t.example == 0].groupby("fields").n.sum().to_dict() == {4:1,5:34,6:2}
    assert t.query("example == 1 and status == 'exact'").n.sum() == 6
    print("Archive and S17–S21 aggregate checks passed.")

if __name__ == "__main__":
    check()
