import json
import numpy as np
from .config import load_config
from .core import simulate, simulate_dense
from .qutip_ref import simulate_qutip


def max_diff(a, b):
    return float(np.max(np.abs(a - b)))


def rel_drift(e, floor):
    """Relative energy drift series |e(t)-e(0)| / max(|e(0)|, floor)."""
    return np.abs(e - e[0]) / max(abs(e[0]), floor)


def check_problem(problem, times, dense=True, qutip=True):
    floor = load_config()["tolerances"]["energy_floor"]
    r = simulate(problem, times)
    drift_t = rel_drift(r["obs"][:, 3], floor)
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
