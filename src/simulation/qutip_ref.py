"""Independent implementation: separate Hamiltonian construction and a different solver (QuTiP)."""
import numpy as np
import qutip as qt


def _op(sig, i, N):
    return qt.tensor([sig if j == i else qt.qeye(2) for j in range(N)])


def simulate_qutip(problem, times, atol=1e-12, rtol=1e-10):
    N, p, fam = problem["N"], problem["params"], problem["family"]
    X = [_op(qt.sigmax(), i, N) for i in range(N)]
    Y = [_op(qt.sigmay(), i, N) for i in range(N)]
    Z = [_op(qt.sigmaz(), i, N) for i in range(N)]
    H = 0 * X[0]
    if fam == "tfim":
        H = H - p["J"] * sum(X[i] * X[i + 1] for i in range(N - 1)) - p["hx"] * sum(Z)
    elif fam == "lfim":
        H = H - p["J"] * sum(Z[i] * Z[i + 1] for i in range(N - 1)) - p["hx"] * sum(X) - p["hz"] * sum(Z)
    else:
        H = H + p["J"] * sum(X[i] * X[i + 1] + Y[i] * Y[i + 1] + p["delta"] * Z[i] * Z[i + 1]
                             for i in range(N - 1)) + p["hz"] * sum(Z)
    kets = [qt.Qobj(np.array([[np.cos(t / 2)], [np.exp(1j * f) * np.sin(t / 2)]]))
            for t, f in zip(problem["theta"], problem["phi"])]
    psi0 = qt.tensor(kets)
    e_ops = [sum(Z) / N, sum(X) / N, sum(Z[i] * Z[i + 1] for i in range(N - 1)) / (N - 1), H / N]
    res = qt.sesolve(H, psi0, times, e_ops=e_ops,
                     options={"method": "dop853", "atol": atol, "rtol": rtol, "nsteps": 10 ** 6})
    return np.real(np.array(res.expect)).T
