"""Unit tests with hand-computed arrays for the Phase 5 modules (step 5.1)."""
import numpy as np
import pytest

from uncertainty import conformal as C
from shift_audit import aci as I, apply as A, conditional as K, weighted as W


def test_extend_last_repeats_last_element():
    v = np.arange(101.0)
    e = A.extend_last(v, 201)
    assert e.shape == (201,) and np.all(e[:101] == v) and np.all(e[101:] == 100.0)
    m = np.arange(2 * 101.0).reshape(2, 101)
    e2 = A.extend_last(m, 150)
    assert e2.shape == (2, 150) and np.all(e2[:, 101:] == m[:, -1:])
    with pytest.raises(ValueError):
        A.extend_last(v, 50)


def test_scaled_band_extension():
    rng = np.random.default_rng(0)
    Z = {"kind": np.str_("scaled"), "q": rng.random((3, 2, 4, 101)), "sigma": rng.random((2, 4, 101)) + 0.1}
    yhat = rng.random((5, 201))
    lo, hi = A.band_from_store(Z, 2, 1, 3, 201, yhat=yhat)
    half = (hi - lo) / 2
    want = Z["q"][2, 1, 3] * Z["sigma"][1, 3]
    assert np.allclose(half[:, :101], want)
    assert np.allclose(half[:, 101:], want[-1])
    lo1, hi1 = A.band_from_store(Z, 2, 1, 3, 101, yhat=yhat[:, :101])
    p = {"kind": np.str_("scaled"), "q": Z["q"][2, 1, 3], "sigma": Z["sigma"][1, 3]}
    lo2, hi2 = C.apply_band(p, yhat=yhat[:, :101])
    assert np.array_equal(lo1, lo2) and np.array_equal(hi1, hi2)


def test_cqr_band_extension():
    rng = np.random.default_rng(1)
    Z = {"kind": np.str_("cqr"), "q": rng.random((2, 1, 4, 101)), "sigma": np.zeros(0)}
    qlo, qhi = rng.random((4, 201)), rng.random((4, 201)) + 1
    lo, hi = A.band_from_store(Z, 1, 0, 2, 201, qlo=qlo, qhi=qhi)
    q = A.extend_last(Z["q"][1, 0, 2], 201)
    assert np.allclose(lo, qlo - q) and np.allclose(hi, qhi + q)


def test_param_path():
    assert str(A.param_path("tfim", "sc_sim", 0.1)).endswith("tfim/conformal_fno_p_sc_sim_a100.npz")
    assert str(A.param_path("xxz", "cqr_pw", 0.05)).endswith("xxz/conformal_fno_q_cqr_pw_a050.npz")


@pytest.mark.parametrize("alpha", [0.1, 0.05])
def test_weighted_quantile_with_unit_weights_is_the_rank_rule(alpha):
    s = np.random.default_rng(2).random(240)
    got = W.weighted_quantile(s, np.ones(240), np.ones(7), alpha)
    assert np.all(got == C.conformal_quantile(s, alpha))


def test_weighted_quantile_hand_example_and_infinite():
    s, w = np.array([3.0, 1.0, 2.0]), np.array([2.0, 1.0, 1.0])  # sorted scores 1, 2, 3 with weights 1, 1, 2
    assert W.weighted_quantile(s, w, [1.0], 0.5)[0] == 3.0       # target 0.5 * 5 = 2.5, cumulative 1, 2, 4
    assert W.weighted_quantile(s, w, [100.0], 0.5)[0] == np.inf  # target 52 exceeds the total mass 4
    assert W.weighted_quantile(np.arange(5.0), np.ones(5), [1.0], 0.1)[0] == np.inf  # k = 6 > n = 5


def test_pooled_quantile_with_unit_weights_matches_phase4():
    s = np.random.default_rng(3).random((40, 11))
    got = W.weighted_quantile_pooled(s, np.ones(40), np.ones(3), 0.1)
    assert np.all(got == C.conformal_quantile(s, 0.1))


def test_density_ratio_weights():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2000, 1)), rng.normal(size=(2000, 1))
    wc, wn = W.density_ratio_weights(a, b)
    assert abs(wc.mean() - 1) < 0.15 and abs(wn.mean() - 1) < 0.15
    c = rng.normal(loc=1.0, size=(2000, 1))
    wc, wn = W.density_ratio_weights(a, c)
    order = np.argsort(c[:, 0])
    assert np.all(np.diff(wn[order]) >= -1e-12) and np.all(np.isfinite(wn)) and np.all(wn > 0)


def test_ess_and_features():
    assert W.effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    assert W.effective_sample_size([1.0, 0, 0, 0]) == pytest.approx(1.0)
    p = np.array([[1.0, 0.5, -0.3, np.nan], [1.0, 0.6, 0.4, np.nan]])
    assert np.allclose(W.param_features("lfim", p), [[0.5, 0.3], [0.6, 0.4]])
    assert np.allclose(W.param_features("tfim", p), [[0.5], [0.6]])
    assert W.size_features([14, 16]).shape == (2, 1)


@pytest.mark.parametrize("mode", ["cross", "traj"])
def test_aci_gamma_zero_is_the_fixed_band(mode):
    s = np.arange(1.0, 101.0)  # n = 100, alpha 0.1: k = ceil(101 * 0.9) = 91
    out = I.aci_run(np.zeros((4, 6)), np.zeros((4, 6)), s, 0.1, 0.0, mode)
    assert np.all(out["radius"] == 91.0) and out["covered"].all()


def test_aci_all_covered_and_all_missed_paths():
    s = np.arange(1.0, 101.0)
    out = I.aci_run(np.zeros((3, 5)), np.zeros((3, 5)), s, 0.1, 0.05, "cross")
    assert out["alpha_path"][0, 3] == pytest.approx(0.115)          # alpha + t * gamma * alpha
    out = I.aci_run(np.full((3, 5), 1000.0), np.zeros((3, 5)), s, 0.1, 0.05, "cross")
    assert out["alpha_path"][0, 1] == pytest.approx(0.055)
    assert out["radius"][0, 3] == np.inf and out["covered"][:, 3].all()  # alpha_3 = -0.035 -> infinite band


def test_aci_bound_values():
    assert I.aci_bound(0.1, 0.01, 100) == pytest.approx(0.91)
    assert I.aci_bound(0.1, 0.05, 100) == pytest.approx(0.19)
    assert I.aci_bound(0.1, 0.1, 100) == pytest.approx(0.10)


def test_phase_bin():
    assert list(K.phase_bin("tfim", np.array([[1, 1.0, np.nan, np.nan], [1, 1.2, np.nan, np.nan], [1, 0.6, np.nan, np.nan]]))) == [0, 1, 2]
    assert list(K.phase_bin("xxz", np.array([[1, np.nan, 0, 1.05], [1, np.nan, 0, 0.7], [1, np.nan, 0, 1.5]]))) == [0, 2, 2]
    assert list(K.phase_bin("lfim", np.array([[1, 0.2, 0, np.nan], [1, 0.4, 0, np.nan], [1, 0.6, 0, np.nan]]))) == [0, 1, 2]


def test_coverage_grouping():
    cov, cnt = K.coverage_by_group(np.array([1, 0, 1, 1.0]), np.array([0, 0, 1, 1]), 3)
    assert cov[0] == 0.5 and cov[1] == 1.0 and np.isnan(cov[2]) and list(cnt) == [2, 2, 0]
    inside = np.array([[1, 0, 1, 1], [1, 1, 0, 1]], dtype=bool)
    assert np.allclose(K.coverage_by_time_bin(inside, np.array([0, 0, 1, 1]), 2), [0.75, 0.75])


def test_cell_bootstrap_known_case_and_reproducibility():
    cells = np.array(["a", "a", "b", "b"])
    num = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=float)
    den = np.ones((4, 2))
    stat = lambda r: r[:, 0] - r[:, 1]
    r1 = K.cell_bootstrap(cells, num, den, stat, n_boot=200, seed=5)
    r2 = K.cell_bootstrap(cells, num, den, stat, n_boot=200, seed=5)
    assert r1["estimate"] == 1.0 and r1["ci_lo"] == 1.0 and r1["ci_hi"] == 1.0
    assert r1["p_greater"] == pytest.approx(1 / 201) and r1["p_less"] == 1.0 and r1["n_cells"] == 2
    assert np.array_equal(r1["boot"], r2["boot"])


def test_holm_hand_example():
    assert np.allclose(K.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
