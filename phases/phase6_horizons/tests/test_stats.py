import numpy as np
from horizons import stats6 as ST


def test_auroc_exact_bruteforce():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 6, 300).astype(float); y = rng.random(300) < 0.3
    pos, neg = x[y], x[~y]
    ref = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert np.isclose(ST.auroc_exact(x, y), ref)
    assert np.isnan(ST.auroc_exact(x, np.zeros(300, bool)))


def test_binned_equals_exact_on_few_values():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 8, (40, 25)).astype(float); y = rng.random((40, 25)) < 0.4
    ci = np.repeat(np.arange(8), 5); nc = 8
    pos, neg = ST.binned(x, y, ci, nc)
    assert np.isclose(ST.auc_from_counts(np.ones((1, nc)), pos, neg)[0], ST.auroc_exact(x, y))


def test_cluster_mean_boot_identity():
    rng = np.random.default_rng(2)
    v = rng.random(60); ci = np.repeat(np.arange(12), 5)
    assert np.isclose(ST.cluster_mean_boot(v, ci, 12, np.ones((1, 12)))[0], v.mean())
    assert 0 < ST.pval(np.array([0.1, 0.2, 0.3])) <= 1
