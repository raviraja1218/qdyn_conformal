import numpy as np
from qeval import metrics as M


def test_pooled_relerr_known_and_degenerate():
    assert abs(M.pooled_relerr(np.array([[3., 0.]]), np.array([[3., 4.]])) - 0.8) < 1e-12
    assert np.isnan(M.pooled_relerr(np.ones((2, 3)), np.zeros((2, 3))))


def test_persistence_holds_initial_value():
    y = np.array([[1., 2., 3.], [0., 5., 5.]])
    assert np.array_equal(M.persistence(y), np.array([[1., 1., 1.], [0., 0., 0.]]))


def test_clopper_pearson_known():
    lo, hi = M.clopper_pearson(0, 10); assert lo == 0 and abs(hi - (1 - 0.025 ** 0.1)) < 1e-6


def test_conformal_quantile_unbounded_when_k_exceeds_n():
    assert np.isinf(M.conformal_quantile(np.arange(10.), 0.05))      # k = ceil(11*0.95) = 11 > 10
    assert M.conformal_quantile(np.arange(100.), 0.1) == 90.0         # k = ceil(101*0.9) = 91 -> 91st smallest value


def test_conformal_finite_sample_coverage():
    rng = np.random.default_rng(0); n, reps, hit = 99, 4000, 0.0
    for _ in range(reps):
        s = rng.random(n); q = M.conformal_quantile(s, 0.1); hit += rng.random() <= q
    assert 0.89 < hit / reps < 0.91


def test_crc_validity_synthetic():
    rng = np.random.default_rng(1); grid = np.linspace(0, 1, 201); risks = []
    for _ in range(400):
        z = rng.random(100); loss = (grid[None, :] >= z[:, None]).astype(float)
        g = M.crc_select(loss, 0.1); risks.append(0.0 if g is None else grid[g])   # true risk of lambda is lambda
    assert 0.07 < np.mean(risks) <= 0.105


def test_horizon_functions():
    times = np.array([0., 1., 2., 3.]); cm = np.array([[0., .1, .2, .5]])
    assert M.certified_horizon(cm, times, 0.2)[0] == 2.0 and M.certified_horizon(cm, times, -1)[0] == -1.0
    assert M.failure_time(np.array([[0., 0., .1, .1]]), times, 0.05)[0] == 2.0
    assert np.isinf(M.failure_time(np.zeros((1, 4)), times, 0.05)[0])
    L = M.horizon_loss(cm, times, np.array([2.0]), np.array([0., .1, .2, .5]))
    assert L.tolist() == [[0., 0., 1., 1.]]


def test_relerr_numerically_zero_denominator_is_unestimable():
    y = np.full((3, 4), 1e-13)
    assert np.isnan(M.pooled_relerr(y + 1.0, y))
    assert not np.isnan(M.pooled_relerr(np.ones((3, 4)) * 1.1, np.ones((3, 4))))
