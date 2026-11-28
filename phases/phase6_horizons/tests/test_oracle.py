import numpy as np
from horizons.oracle import first_exceed_index, oracle_horizon
from qeval.metrics import failure_time

T = np.linspace(0, 5, 101)


def test_basic_cases():
    err = np.zeros((4, 101))
    err[0, 10:] = 0.2            # first exceedance at index 10
    err[1, 0] = 0.3              # exceeds at t=0
    err[2, 100] = 0.06           # exceeds at the last point
    err[3, :] = 0.05             # equal to eps: not a failure (strict)
    idx = first_exceed_index(err, 0.05)
    assert idx.tolist() == [10, 0, 100, 101]
    h, cens = oracle_horizon(idx, T)
    assert np.isclose(h[0], T[9]) and h[1] == -1.0 and np.isclose(h[2], T[99])
    assert np.isclose(h[3], T[-1]) and cens.tolist() == [False, False, False, True]


def test_regression_against_qeval_failure_time():
    rng = np.random.default_rng(0)
    err = np.abs(np.cumsum(rng.normal(0, 0.01, (200, 101)), 1))
    idx = first_exceed_index(err, 0.05)
    tf = np.asarray(failure_time(err, T, 0.05))
    ok = idx < 101
    assert np.array_equal(np.isinf(tf), ~ok)
    assert np.allclose(T[idx[ok]], tf[ok], atol=1e-12)
