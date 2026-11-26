import numpy as np
import pytest
from simulation import load_config, time_grid, make_problems, simulate, build_model
from simulation.validation import check_problem, rel_drift

CFG = load_config()
TOL = CFG["tolerances"]
TIMES = time_grid(CFG)
FAMS = ["tfim", "lfim", "xxz"]
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)


def _site(op, i, N):
    out = np.array([[1.0 + 0j]])
    for j in range(N):
        out = np.kron(out, op if j == i else np.eye(2))
    return out


def _H_explicit(fam, p, N):
    """Hamiltonians written directly from preregistration doc 02, sections 2.1 to 2.3."""
    J = p["J"]
    X = [_site(PX, i, N) for i in range(N)]
    Y = [_site(PY, i, N) for i in range(N)]
    Z = [_site(PZ, i, N) for i in range(N)]
    if fam == "tfim":
        return -J * sum(X[i] @ X[i + 1] for i in range(N - 1)) - p["hx"] * sum(Z)
    if fam == "lfim":
        return -J * sum(Z[i] @ Z[i + 1] for i in range(N - 1)) - p["hx"] * sum(X) - p["hz"] * sum(Z)
    return (J * sum(X[i] @ X[i + 1] + Y[i] @ Y[i + 1] + p["delta"] * Z[i] @ Z[i + 1] for i in range(N - 1))
            + p["hz"] * sum(Z))


@pytest.mark.parametrize("fam", FAMS)
def test_hamiltonian_matches_preregistration(fam):
    for pb in make_problems(fam, 4, 6, 21, CFG):
        H = build_model(fam, 4, pb["params"]).H.toarray()
        assert np.abs(H - _H_explicit(fam, pb["params"], 4)).max() < 1e-13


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
        assert rel_drift(o[:, 3], TOL["energy_floor"]).max() <= TOL["energy_drift"]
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
    """TFIM with J = 0: H = -hx sum Z. m_z, c_zz, e constant; m_x(t) = mean sin(th) cos(phi - 2 hx t)."""
    N, h = 8, 0.7
    rng = np.random.default_rng(5)
    theta = np.arccos(rng.uniform(-1, 1, N)); phi = rng.uniform(0, 2 * np.pi, N)
    prob = dict(family="tfim", N=N, params={"J": 0.0, "hx": h}, theta=theta, phi=phi, kind="sphere")
    o = simulate(prob, TIMES)["obs"]
    t = TIMES[:, None]
    mx = (np.sin(theta) * np.cos(phi - 2 * h * t)).mean(axis=1)
    assert np.abs(o[:, 0] - np.cos(theta).mean()).max() < 1e-9
    assert np.abs(o[:, 1] - mx).max() < 1e-9
    assert np.abs(o[:, 2] - (np.cos(theta[:-1]) * np.cos(theta[1:])).mean()).max() < 1e-9
    assert np.abs(o[:, 3] - (-h * np.cos(theta).mean())).max() < 1e-9


@pytest.mark.parametrize("N", [8, 10])
def test_xxz_mz_conserved(N):
    for p in make_problems("xxz", N, 20, 6, CFG):
        o = simulate(p, TIMES)["obs"]
        assert np.ptp(o[:, 0]) <= TOL["conserved"]


def _parity_signs(N):
    x = np.arange(2 ** N); pc = np.zeros(2 ** N, dtype=int)
    while x.any():
        pc += x & 1; x = x >> 1
    return 1 - 2 * (pc & 1)          # eigenvalues of prod sigma_z


@pytest.mark.parametrize("N", [8, 10])
def test_tfim_parity_conserved(N):
    sgn = _parity_signs(N)
    for p in make_problems("tfim", N, 10, 7, CFG):
        S = simulate(p, TIMES, return_states=True)["states"]
        par = np.einsum("ti,i,ti->t", S.conj(), sgn, S).real
        assert np.ptp(par) <= 1e-9


def test_determinism():
    a = make_problems("lfim", 8, 3, 11, CFG)
    b = make_problems("lfim", 8, 3, 11, CFG)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa["theta"], pb["theta"])
        assert np.array_equal(simulate(pa, TIMES)["obs"], simulate(pb, TIMES)["obs"])
