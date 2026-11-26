import numpy as np
import pytest
from simulation import (load_config, time_grid, make_problems, simulate, build_model)
from simulation.validation import check_problem

CFG = load_config()
TOL = CFG["tolerances"]
TIMES = time_grid(CFG)
FAMS = ["tfim", "lfim", "xxz"]


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("N", [8, 10])
def test_hermitian(fam, N):
    for p in make_problems(fam, N, 4, 1, CFG):
        H = build_model(fam, N, p["params"]).H
        assert abs(H - H.conj().T).max() < 1e-14


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("N", [8, 10])
def test_norm_energy_bounds(fam, N):
    for p in make_problems(fam, N, 20, 2, CFG):
        r = simulate(p, TIMES)
        o = r["obs"]
        assert r["norm_err"].max() <= TOL["norm"]
        assert np.abs(o[:, 3] - o[0, 3]).max() <= TOL["energy_drift"]
        assert np.all(np.isfinite(o))
        for j in range(3):
            assert np.abs(o[:, j]).max() <= 1 + 1e-12
        gersh = np.abs(build_model(fam, N, p["params"]).H).sum(axis=1).max() / N
        assert np.abs(o[:, 3]).max() <= gersh + 1e-12


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("N,n", [(8, 20), (10, 3)])
def test_dense_agreement(fam, N, n):
    for p in make_problems(fam, N, n, 3, CFG):
        row, _ = check_problem(p, TIMES, dense=True, qutip=False)
        assert row["dense_diff"] <= TOL["dense_agreement"], row


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("N,n", [(8, 30), (10, 3)])
def test_qutip_agreement(fam, N, n):
    for p in make_problems(fam, N, n, 4, CFG):
        row, _ = check_problem(p, TIMES, dense=False, qutip=True)
        assert row["qutip_diff"] <= TOL["sim_agreement"], row


def test_decoupled_spins_closed_form():
    N, h = 8, 0.7
    rng = np.random.default_rng(5)
    theta = np.arccos(rng.uniform(-1, 1, N)); phi = rng.uniform(0, 2 * np.pi, N)
    prob = dict(family="tfim", N=N, params={"J": 0.0, "h": h}, theta=theta, phi=phi, kind="cap")
    o = simulate(prob, TIMES)["obs"]
    t = TIMES[:, None]
    z = np.cos(theta) * np.cos(2 * h * t) - np.sin(theta) * np.sin(phi) * np.sin(2 * h * t)
    mx = np.mean(np.sin(theta) * np.cos(phi))
    assert np.abs(o[:, 0] - z.mean(axis=1)).max() < 1e-9
    assert np.abs(o[:, 1] - mx).max() < 1e-9
    assert np.abs(o[:, 2] - (z[:, :-1] * z[:, 1:]).mean(axis=1)).max() < 1e-9
    assert np.abs(o[:, 3] - (-h * mx)).max() < 1e-9


@pytest.mark.parametrize("N", [8, 10])
def test_xxz_mz_conserved(N):
    for p in make_problems("xxz", N, 20, 6, CFG):
        o = simulate(p, TIMES)["obs"]
        assert np.ptp(o[:, 0]) <= TOL["conserved"]


@pytest.mark.parametrize("N", [8, 10])
def test_tfim_parity_conserved(N):
    for p in make_problems("tfim", N, 10, 7, CFG):
        S = simulate(p, TIMES, return_states=True)["states"]
        par = np.einsum("ti,ti->t", S.conj(), S[:, ::-1]).real   # P = prod sx flips all bits
        assert np.ptp(par) <= 1e-9


def test_determinism():
    a = make_problems("lfim", 8, 3, 11, CFG)
    b = make_problems("lfim", 8, 3, 11, CFG)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa["theta"], pb["theta"])
        assert np.array_equal(simulate(pa, TIMES)["obs"], simulate(pb, TIMES)["obs"])
