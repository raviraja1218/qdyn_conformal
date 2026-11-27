"""Reader for the 609-trajectory pilot (data/raw_trajectories/pilot). Separate from the locked loader; the pilot is disjoint from every final set."""
import numpy as np
from simulation import load_config
from simulation.config import ROOT
from qdata.loader import TrajSet, init_features, param_features, _PER
PILOT_SETS = ("train", "val", "ccal", "tcal", "test", "S2", "S2N18", "S3", "S4a", "S4b")

def load_pilot(family, set_name, cfg=None, root=None):
    cfg = cfg or load_config(); root = root or ROOT
    path = root / "data/raw_trajectories/pilot" / f"pilot_{family}_{set_name}.npz"; z = np.load(path)
    miss = [k for k in _PER + ["times"] if k not in z.files]
    assert not miss, f"{path} lacks {miss}; has {z.files}"
    A = {k: z[k] for k in _PER}; o = np.argsort(A["index"], kind="stable"); A = {k: v[o] for k, v in A.items()}
    return TrajSet(family, "pilot_" + set_name, A["traj_id"].astype(str), A["index"], A["N"].astype(int), A["params"], A["theta"], A["phi"],
                   A["obs"], z["times"], A["cell_id"].astype(str), A["init_kind"].astype(str), A["s3_region"].astype(int),
                   param_features(family, A["params"], cfg), init_features(A["theta"], A["phi"], A["N"]))
