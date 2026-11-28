"""Label-free covariates of the shift sets that p5data does not expose (Phase 5 step 5.3).
Reads only traj_id, N, theta, phi, mask from the raw shift-set files and the ID ranges from configs/phase2.json.
It never opens the observables."""
import glob
import json

import numpy as np

_COLS = {"tfim": {"hx": 1}, "lfim": {"hx": 1, "hz": 2}, "xxz": {"delta": 3, "hz": 2}}


def id_ranges(family, cfg_path="configs/phase2.json"):
    with open(cfg_path) as f:
        cfg = json.load(f)
    return {k: tuple(v) for k, v in cfg["families"][family]["params"].items()}


def s3_margin(family, params):
    """Distance outside the configured ID domain along the shifted axis (Phase 2 audit definition)."""
    p = np.asarray(params, dtype=np.float64)
    mg = np.full(len(p), np.nan)
    for k, (lo, hi) in id_ranges(family).items():
        x = p[:, _COLS[family][k]]
        m = np.maximum(lo - x, x - hi)
        mg = np.where(m > 1e-12, m, mg)
    return mg


def _raw_angles(family, set_name):
    out = {}
    for f in sorted(glob.glob(f"data/raw_trajectories/{family}/{set_name}/batch_*.npz")):
        z = np.load(f, allow_pickle=False)
        ids, th, ph, mk = z["traj_id"], z["theta"], z["phi"], z["mask"]
        for i, t in enumerate(ids):
            out[str(t)] = (th[i][mk[i]].copy(), ph[i][mk[i]].copy())
    return out


def s4_descriptors(family, set_name, ids):
    """S4a: polarization = mean cos(theta) over sites. S4b: wall_pos = first site where the bit flips / N."""
    raw = _raw_angles(family, set_name)
    pol = np.full(len(ids), np.nan)
    wall = np.full(len(ids), np.nan)
    for j, t in enumerate(ids):
        th, _ = raw[str(t)]
        pol[j] = np.cos(th).mean()
        bits = th > np.pi / 2
        flips = np.flatnonzero(bits != bits[0])
        wall[j] = flips[0] / len(bits) if flips.size else np.nan
    return {"polarization": pol, "wall_pos": wall}
