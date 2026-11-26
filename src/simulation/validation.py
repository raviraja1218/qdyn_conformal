import json
import numpy as np
from .core import simulate, simulate_dense
from .qutip_ref import simulate_qutip


def max_diff(a, b):
    return float(np.max(np.abs(a - b)))


def check_problem(problem, times, dense=True, qutip=True):
    r = simulate(problem, times)
    drift_t = np.abs(r["obs"][:, 3] - r["obs"][0, 3])
    row = {
        "family": problem["family"], "N": problem["N"], "kind": problem["kind"],
        "params": json.dumps(problem["params"]),
        "norm_err": float(r["norm_err"].max()),
        "energy_drift": float(drift_t.max()),
        "mz_range": float(np.ptp(r["obs"][:, 0])),
        "dense_diff": max_diff(r["obs"], simulate_dense(problem, times)) if dense else np.nan,
        "qutip_diff": max_diff(r["obs"], simulate_qutip(problem, times)) if qutip else np.nan,
    }
    return row, drift_t
