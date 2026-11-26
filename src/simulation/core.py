"""Exact simulator: sparse Hamiltonians, Al-Mohy-Higham expm_multiply, observables on the fly."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.sparse.linalg import expm_multiply

_C = np.complex128
SX = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=_C))
SY = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=_C))
SZ = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=_C))


def site_op(sig, i, N):
    left = sp.identity(2 ** i, format="csr", dtype=_C)
    right = sp.identity(2 ** (N - i - 1), format="csr", dtype=_C)
    return sp.kron(sp.kron(left, sig, format="csr"), right, format="csr")


@dataclass
class Model:
    N: int
    H: sp.csr_matrix
    Mx: sp.csr_matrix
    Mz_diag: np.ndarray
    Czz_diag: np.ndarray

    def observables(self, S):
        """S: (k, dim) states. Returns obs (k,4) = [m_z, m_x, c_zz, e] and norm error (k,)."""
        p = (S.conj() * S).real
        mz = p @ self.Mz_diag
        czz = p @ self.Czz_diag
        mx = (S.conj() * (self.Mx @ S.T).T).sum(axis=1).real
        e = (S.conj() * (self.H @ S.T).T).sum(axis=1).real / self.N
        return np.stack([mz, mx, czz, e], axis=1), np.abs(p.sum(axis=1) - 1.0)


def build_model(family, N, p):
    J = p["J"]
    X = [site_op(SX, i, N) for i in range(N)]
    Z = [site_op(SZ, i, N) for i in range(N)]
    dim = 2 ** N
    H = sp.csr_matrix((dim, dim), dtype=_C)
    if family == "tfim":        # H = -J sum XX - hx sum Z   (doc 02, 2.1)
        for i in range(N - 1):
            H = H - J * (X[i] @ X[i + 1])
        for i in range(N):
            H = H - p["hx"] * Z[i]
    elif family == "lfim":      # H = -J sum ZZ - hx sum X - hz sum Z   (doc 02, 2.2)
        for i in range(N - 1):
            H = H - J * (Z[i] @ Z[i + 1])
        for i in range(N):
            H = H - p["hx"] * X[i] - p["hz"] * Z[i]
    elif family == "xxz":       # H = J sum (XX + YY + Delta ZZ) + hz sum Z   (doc 02, 2.3)
        Y = [site_op(SY, i, N) for i in range(N)]
        for i in range(N - 1):
            H = H + J * (X[i] @ X[i + 1] + Y[i] @ Y[i + 1] + p["delta"] * (Z[i] @ Z[i + 1]))
        for i in range(N):
            H = H + p["hz"] * Z[i]
    else:
        raise ValueError(family)
    H = H.tocsr()
    Mx = (sum(X) / N).tocsr()
    zd = [z.diagonal().real for z in Z]
    Mz = sum(zd) / N
    Czz = sum(zd[i] * zd[i + 1] for i in range(N - 1)) / (N - 1)
    return Model(N, H, Mx, Mz, Czz)


def product_state(theta, phi):
    psi = np.array([1.0 + 0j])
    for t, f in zip(theta, phi):
        psi = np.kron(psi, np.array([np.cos(t / 2), np.exp(1j * f) * np.sin(t / 2)]))
    return psi


def _dt(times):
    d = np.diff(times)
    assert np.allclose(d, d[0], rtol=0, atol=1e-12), "time grid must be uniform"
    return float(d[0])


def simulate(problem, times, chunk=25, return_states=False):
    model = build_model(problem["family"], problem["N"], problem["params"])
    psi = product_state(problem["theta"], problem["phi"])
    dt, nt = _dt(times), len(times)
    A = -1j * model.H
    obs = np.empty((nt, 4)); nerr = np.empty(nt)
    states = [] if return_states else None

    def record(i0, S):
        o, n = model.observables(S)
        obs[i0:i0 + len(S)] = o; nerr[i0:i0 + len(S)] = n
        if return_states:
            states.append(S.copy())

    record(0, psi[None, :])
    i = 0
    while i < nt - 1:
        k = min(chunk, nt - 1 - i)
        S = expm_multiply(A, psi, start=0.0, stop=dt * k, num=k + 1, endpoint=True)[1:]
        record(i + 1, S)
        psi = S[-1]
        i += k
    out = {"obs": obs, "norm_err": nerr}
    if return_states:
        out["states"] = np.vstack(states)
    return out


def simulate_dense(problem, times):
    """Dense reference: one dense matrix exponential of the time step, applied repeatedly."""
    model = build_model(problem["family"], problem["N"], problem["params"])
    psi = product_state(problem["theta"], problem["phi"])
    dt = _dt(times)
    U = sla.expm(-1j * dt * model.H.toarray())
    S = np.empty((len(times), len(psi)), dtype=_C)
    S[0] = psi
    for k in range(1, len(times)):
        S[k] = U @ S[k - 1]
    return model.observables(S)[0]
