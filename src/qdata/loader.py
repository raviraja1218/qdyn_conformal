"""Production loader for the Phase 2 datasets.

Train/val/ccal/tcal are open. test and all shift sets are sealed: loading them
needs unseal=True, so nothing touches them by accident during model development.
"""
from dataclasses import dataclass, replace
import numpy as np
from simulation import load_config
from simulation.config import ROOT
from simulation.datagen import PARAM_KEYS

FAMS = ("tfim", "lfim", "xxz")
OBS = ("m_z", "m_x", "c_zz", "e")
SEALED = frozenset({"test", "S2", "S2N18", "S3", "S4a", "S4b"})
_PER = ["traj_id", "index", "N", "params", "theta", "phi", "obs", "cell_id", "init_kind", "s3_region"]


@dataclass
class TrajSet:
    family: str
    set_name: str
    ids: np.ndarray
    index: np.ndarray
    N: np.ndarray
    params: np.ndarray      # (n, 4): J, hx, hz, delta (NaN where unused)
    theta: np.ndarray       # (n, PAD)
    phi: np.ndarray
    obs: np.ndarray         # (n, T, 4): m_z, m_x, c_zz, e
    times: np.ndarray       # (T,)
    cell: np.ndarray
    kind: np.ndarray
    s3_region: np.ndarray
    x_param: np.ndarray     # (n, 2) family parameters, zero padded
    x_init: np.ndarray      # (n, 6) size-agnostic initial-state features

    def window(self, lo, hi):
        """Keep lo < tau <= hi (e.g. window(5, 10) is the S1 evaluation window)."""
        sel = (self.times > lo + 1e-9) & (self.times <= hi + 1e-9)
        return replace(self, obs=self.obs[:, sel], times=self.times[sel])


def init_features(theta, phi, N):
    """Per state: mean Bloch vector (x, y, z) and mean nearest-neighbour product (xx, yy, zz)."""
    out = np.zeros((len(N), 6))
    for i, n in enumerate(N):
        n = int(n); th, ph = theta[i, :n], phi[i, :n]
        v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        out[i, :3] = v.mean(0); out[i, 3:] = (v[:-1] * v[1:]).mean(0)
    return out


def param_features(family, params, cfg):
    cols = [PARAM_KEYS.index(k) for k in cfg["families"][family]["params"]]
    p = np.nan_to_num(params[:, cols]); out = np.zeros((len(p), 2)); out[:, :p.shape[1]] = p
    return out


def load_set(family, set_name, *, unseal=False, cfg=None, root=None):
    if set_name in SEALED and not unseal:
        raise PermissionError(f"{set_name} is sealed; pass unseal=True only for final evaluation")
    cfg = cfg or load_config(); root = root or ROOT
    files = sorted((root / "data/raw_trajectories" / family / set_name).glob("batch_*.npz"))
    if not files:
        raise FileNotFoundError(f"no batches for {family}/{set_name}")
    parts, times = {k: [] for k in _PER}, None
    for f in files:
        z = np.load(f)
        if times is None:
            times = z["times"]
        elif not np.array_equal(times, z["times"]):
            raise ValueError(f"time grid differs in {f}")
        for k in _PER:
            parts[k].append(z[k])
    A = {k: np.concatenate(v, 0) for k, v in parts.items()}
    o = np.argsort(A["index"], kind="stable"); A = {k: v[o] for k, v in A.items()}
    return TrajSet(family, set_name, A["traj_id"].astype(str), A["index"], A["N"].astype(int), A["params"], A["theta"], A["phi"],
                   A["obs"], times, A["cell_id"].astype(str), A["init_kind"].astype(str), A["s3_region"].astype(int),
                   param_features(family, A["params"], cfg), init_features(A["theta"], A["phi"], A["N"]))
