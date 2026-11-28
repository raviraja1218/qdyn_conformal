import numpy as np
from horizons import crc6 as C
from horizons.oracle import first_exceed_index
from qeval.metrics import horizon_loss, failure_time, crc_select


def _case(seed=0, n=60, T=101):
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 5, T)
    cm = np.maximum.accumulate(np.abs(np.cumsum(rng.normal(0, 0.01, (n, T)), 1)), axis=1)
    err = np.abs(np.cumsum(rng.normal(0, 0.01, (n, T)), 1))
    return times, cm, err


def test_old_convention_equals_horizon_loss():
    times, cm, err = _case()
    grid = np.sort(np.random.default_rng(5).uniform(0, cm.max() * 1.2, 40)); T = len(times)
    fail = first_exceed_index(err, 0.05)
    cnt = C.count_below_grid(cm, grid)
    ref = horizon_loss(cm, times, failure_time(err, times, 0.05), grid)
    assert np.array_equal(C.loss_old_convention(fail, cnt, T), ref)


def test_prereg_differs_only_when_failure_at_stop_index():
    times, cm, err = _case(1)
    grid = np.sort(np.random.default_rng(6).uniform(0, cm.max() * 1.2, 40)); T = len(times)
    fail = first_exceed_index(err, 0.05); cnt = C.count_below_grid(cm, grid)
    new = C.loss_from_counts(fail, cnt, T); old = C.loss_old_convention(fail, cnt, T)
    assert np.all(new >= old)
    diff = new != old
    stop = np.minimum(cnt, T - 1)
    assert np.all((fail[:, None] == stop)[diff] | (cnt >= T)[diff])


def test_loss_monotone_in_lambda_and_synthetic_stop():
    times, cm, err = _case(2); T = len(times)
    grid = C.make_grid(cm); fail = first_exceed_index(err, 0.05)
    loss = C.loss_from_counts(fail, C.count_below_grid(cm, grid), T)
    assert np.all(np.diff(loss, axis=1) >= 0)
    c = np.array([[0, 0.1, 0.2, 0.3]]); cnt = C.count_below(c, 0.2)
    assert cnt.tolist() == [2]
    assert C.loss_from_counts(np.array([2]), cnt, 4).tolist() == [1.0]       # failure exactly at the stop counts
    assert C.loss_old_convention(np.array([2]), cnt, 4).tolist() == [0.0]
    assert C.certified_horizon(cnt, np.arange(4.0), 4).tolist() == [1.0]
    assert C.certified_horizon(np.array([0]), np.arange(4.0), 4).tolist() == [-1.0]
    assert C.certified_horizon(np.array([4]), np.arange(4.0), 4).tolist() == [3.0]


def test_crc_bound_formula():
    rng = np.random.default_rng(3)
    loss = np.sort(rng.random((200, 30)) < np.linspace(0, 0.6, 30), axis=1).astype(float)
    n = 200
    g = C.select(loss, 0.1)
    ok = np.where((n / (n + 1)) * loss.mean(0) + 1 / (n + 1) <= 0.1 + 1e-12)[0]
    assert g == (int(ok.max()) if len(ok) else None)
