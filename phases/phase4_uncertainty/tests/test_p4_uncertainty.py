"""Unit tests with hand-computed arrays (step 4.1 item 4). No project data used,
except the synthetic validity check at the bottom, which tests the code only."""
import numpy as np
import pytest

from uncertainty import conformal as C, heuristics as H, metrics as M, partition as P


def test_rank_k_and_quantile_rule():
    assert C.rank_k(240, 0.1) == 217 and C.rank_k(240, 0.05) == 229
    assert C.rank_k(20, 0.1) == 19 and C.rank_k(9, 0.1) == 9 and C.rank_k(8, 0.1) == 9
    assert C.conformal_quantile([5, 1, 4, 2, 3], 0.2) == 5   # k = ceil(4.8) = 5
    assert C.conformal_quantile([5, 1, 4, 2, 3], 0.5) == 3   # k = 3
    assert C.conformal_quantile([2, 2, 2, 2], 0.5) == 2      # ties
    assert C.conformal_quantile([1, 2, 3, 4], 0.1) == np.inf  # k = 5 > n = 4


def test_time_bins():
    t = np.linspace(0, 5, 101)
    b = C.time_bins(t)
    assert b[0] == 0 and b[19] == 0 and b[20] == 1 and b[99] == 4 and b[100] == 4
    assert np.bincount(b).tolist() == [20, 20, 20, 20, 21]


Y0 = np.zeros((2, 2))
YH = np.array([[1., 2.], [3., 4.]])


def test_sc_pw_and_apply():
    p = C.fit_band("sc_pw", 0.5, Y0, YH)  # pooled |r| = 1,2,3,4; N=4; k=3
    assert p["q"].tolist() == [3., 3.] and int(p["k"]) == 3
    lo, hi = C.apply_band(p, yhat=YH)
    assert np.array_equal(lo, YH - 3) and np.array_equal(hi, YH + 3)


def test_sc_sim():
    p = C.fit_band("sc_sim", 0.5, Y0, YH)  # per-trajectory max = 2, 4; n=2; k=2
    assert p["q"].tolist() == [4., 4.] and int(p["k"]) == 2


def test_mc_pw():
    y = np.zeros((2, 4))
    yhat = np.array([[1., 1., 5., 5.], [2., 2., 6., 6.]])
    p = C.fit_band("mc_pw", 0.5, y, yhat, bins=np.array([0, 0, 1, 1]))
    assert p["q"].tolist() == [2., 2., 6., 6.]


def test_mc_sim():
    y = np.zeros((2, 4))
    yhat = np.array([[1., 1., 5., 5.], [2., 2., 6., 6.]])
    sigma = np.array([1., 1., 2., 2.])
    p = C.fit_band("mc_sim", 0.5, y, yhat, sigma=sigma)  # max scaled = 2.5, 3 -> k=2 -> 3
    assert p["q"].tolist() == [3.] * 4
    lo, hi = C.apply_band(p, yhat=yhat)
    assert np.allclose(hi - yhat, [[3, 3, 6, 6]] * 2)


def test_cqr():
    qlo = np.array([[-1., -1.], [-2., -2.]])
    qhi = np.array([[1., 1.], [2., 2.]])
    y = np.array([[1.5, 0.], [0., 3.]])
    # scores: traj1 [0.5, -1], traj2 [-2, 1]; pooled sorted [-2,-1,0.5,1]; N=4, k=3 -> 0.5
    p = C.fit_band("cqr_pw", 0.5, y, qlo=qlo, qhi=qhi)
    assert p["q"].tolist() == [0.5, 0.5]
    lo, hi = C.apply_band(p, qlo=qlo, qhi=qhi)
    assert np.array_equal(lo, qlo - 0.5) and np.array_equal(hi, qhi + 0.5)
    ps = C.fit_band("cqr_sim", 0.5, y, qlo=qlo, qhi=qhi)  # per-traj max 0.5, 1 -> k=2 -> 1
    assert ps["q"].tolist() == [1., 1.]


def test_infinite_band_when_k_exceeds_n():
    p = C.fit_band("sc_sim", 0.1, np.zeros((4, 3)), np.ones((4, 3)))
    lo, hi = C.apply_band(p, yhat=np.ones((1, 3)))
    assert np.isinf(hi).all() and np.isinf(lo).all()


def test_params_roundtrip(tmp_path):
    p = C.fit_band("mc_sim", 0.5, np.zeros((2, 4)), np.ones((2, 4)), sigma=np.ones(4))
    C.save_params(tmp_path / "p.npz", p)
    q = C.load_params(tmp_path / "p.npz")
    a = C.apply_band(p, yhat=np.ones((3, 4)))
    b = C.apply_band(q, yhat=np.ones((3, 4)))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_metrics_by_hand():
    y = np.array([[0., 0.], [0., 5.]])
    lo, hi = -np.ones((2, 2)), np.ones((2, 2))
    assert M.coverage_pointwise(y, lo, hi) == 0.75
    assert M.coverage_simultaneous(y, lo, hi) == 0.5
    assert M.mean_width(lo, hi) == 2.0
    # width 2 everywhere + one miss of 4 above: 2 + (2/0.5)*4/4 = 2 + 4*... mean over 4 cells
    assert M.interval_score(y, lo, hi, 0.5) == pytest.approx(2 + (2 / 0.5) * 4 / 4)
    assert M.clopper_pearson(10, 10)[1] == 1.0 and M.clopper_pearson(0, 10)[0] == 0.0
    lo_, hi_ = M.clopper_pearson(50, 100)
    assert lo_ == pytest.approx(0.3983, abs=1e-3) and hi_ == pytest.approx(0.6017, abs=1e-3)
    b = M.binomial_band(0.9, 720)
    assert b[1] - 0.9 == pytest.approx(0.0219, abs=1e-4)


def test_heuristics():
    assert H.z_value(0.1) == pytest.approx(1.6449, abs=1e-4) and H.z_value(0.05) == pytest.approx(1.9600, abs=1e-4)
    lo, hi = H.gaussian_interval(np.array([1.]), np.array([2.]), 0.1)
    assert hi[0] - lo[0] == pytest.approx(2 * 1.6449 * 2, abs=1e-3)
    q = np.arange(5.)[None, None, :]  # levels 0.025,0.05,0.5,0.95,0.975 -> values 0..4
    lo, hi = H.quantile_interval(q, (0.025, 0.05, 0.5, 0.95, 0.975), 0.1)
    assert lo[0, 0] == 1 and hi[0, 0] == 3
    lo, hi = H.quantile_interval(q, (0.025, 0.05, 0.5, 0.95, 0.975), 0.05)
    assert lo[0, 0] == 0 and hi[0, 0] == 4
    with pytest.raises(ValueError):
        H.quantile_interval(q[:, :, :4], (0.025, 0.05, 0.95, 0.975), 0.5)
    preds = np.stack([np.full((1, 1), v) for v in (0., 2., 4., 6., 8., 10.)])
    m, s = H.ensemble_draws(preds, 5, 3, np.random.default_rng(0))
    assert m.shape == (3, 1, 1) and np.all(s > 0)
    m2, s2 = H.ensemble_draws(preds, 5, 3, np.random.default_rng(0))
    assert np.array_equal(m, m2) and np.array_equal(s, s2)


def test_partition_deterministic_and_disjoint():
    a = P.repartition_trajectory(960, 240, P.partition_rng("tfim", 7))
    b = P.repartition_trajectory(960, 240, P.partition_rng("tfim", 7))
    c = P.repartition_trajectory(960, 240, P.partition_rng("lfim", 7))
    assert np.array_equal(a[0], b[0]) and not np.array_equal(a[0], c[0])
    assert len(a[0]) == 240 and len(a[1]) == 720 and not set(a[0]) & set(a[1])


def test_synthetic_code_sanity_not_a_result():
    """Code check on exchangeable synthetic residuals: realised simultaneous coverage
    averages k/(n+1). Invented data, used only to test the code; never reported."""
    rng = np.random.default_rng(1)
    n, nt, T = 240, 720, 101
    cov = []
    for _ in range(300):
        r = rng.standard_t(4, size=(n + nt, T)) * np.linspace(0.5, 2, T)
        p = C.fit_band("sc_sim", 0.1, r[:n], np.zeros((n, T)))
        lo, hi = C.apply_band(p, yhat=np.zeros((nt, T)))
        cov.append(M.coverage_simultaneous(r[n:], lo, hi))
    assert abs(np.mean(cov) - 217 / 241) < 0.01
    assert 0.012 < np.std(cov) < 0.032


def test_pipeline_conformal_eval_synthetic():
    """Code check only: conformal_eval runs all six methods on invented arrays."""
    from uncertainty.pipeline import conformal_eval, natural_coverage_key
    rng = np.random.default_rng(0)
    n, T = 60, 101
    y = rng.normal(size=(n + 80, T))
    yh = y + 0.1 * rng.normal(size=y.shape)
    q = np.stack([yh + z * 0.1 for z in (-1.96, -1.64, 0.0, 1.64, 1.96)], axis=2)
    res = conformal_eval(0.1, y[:n], yh[:n], q[:n], y[n:], yh[n:], q[n:], np.full(T, 0.1), C.time_bins(np.linspace(0, 5, 101)))
    assert set(res) == set(C.METHODS)
    for m, v in res.items():
        assert 0 <= v[natural_coverage_key(m)] <= 1 and v["width"] > 0 and v["k"] > 0


def test_crossing_helpers():
    lo = np.array([[0., 2.], [1., 1.]]); hi = np.array([[1., 1.], [3., 1.]])
    assert M.crossed_fraction(lo, hi) == 0.25
    assert M.mean_width_valid(lo, hi) == pytest.approx((1 + 2 + 0) / 3)
    a, b = M.rearrange(lo, hi)
    assert np.all(a <= b) and a[0, 1] == 1 and b[0, 1] == 2
    # a crossed cell is never counted as covered
    assert M.coverage_pointwise(np.array([[1.5]]), np.array([[2.]]), np.array([[1.]])) == 0.0
