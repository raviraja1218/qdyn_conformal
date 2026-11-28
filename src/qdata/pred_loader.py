"""Reader for the Phase 3 prediction store (data/predictions). Phase 4 onwards reads predictions only through this module."""
import numpy as np
from pathlib import Path
from simulation.config import ROOT
FAMILIES = ("tfim", "lfim", "xxz"); VARIANTS = ("fno_p", "fno_d", "fno_q", "don", "gp"); FNO = ("fno_p", "fno_d", "fno_q")
SETS = ("train", "val", "ccal", "tcal", "test", "S2", "S2N18", "S3", "S4a", "S4b", "pilot"); OBS = ("m_z", "m_x", "c_zz", "e")
def _root(root): return Path(root) if root else ROOT
def pred_path(family, variant, seed, set_name, root=None): return _root(root) / f"data/predictions/{family}/{variant}/seed{seed}_{set_name}.npz"
def load_labels(family, set_name, root=None):
    z = np.load(_root(root) / f"data/predictions/{family}/labels_{set_name}.npz"); return {k: z[k] for k in z.files}
def _cat(win, ext): return np.concatenate([win.astype(np.float64), ext[:, win.shape[1]:].astype(np.float64)], 1)
def point_prediction(variant, d):
    """(n, T, 4) point prediction. FNO variants: tau<=5 from the window pass, tau>5 from the extended pass (Amendment 4d)."""
    if variant == "fno_p": return _cat(d["pred_win"], d["pred"])
    if variant == "fno_d": return _cat(d["mean_win"], d["mean"])
    if variant == "fno_q": return _cat(d["q_win"][:, :, 2], d["q"][:, :, 2])
    if variant == "don": return d["pred"].astype(np.float64)
    return d["mean"].astype(np.float64)
def quantiles(variant, d):
    """FNO-D: (n,T,4,4) at levels 0.025,0.05,0.95,0.975. FNO-Q: (n,T,5,4) at 0.025,0.05,0.5,0.95,0.975. Others: None."""
    return _cat(d["q_win"], d["q"]) if variant in ("fno_d", "fno_q") else None
def validate(d, labels, variant, seed, set_name):
    T = 101 if set_name == "train" else 201; n = len(labels["ids"])
    assert np.array_equal(d["ids"].astype(str), labels["ids"].astype(str)), "ids differ from the label file"
    assert len(d["tau"]) == T and np.allclose(d["tau"], np.linspace(0, 10, 201)[:T], atol=1e-6), "tau grid differs"
    assert int(d["n_nonfinite"]) == 0, "file records non-finite values"
    for k in ("commit", "config_sha256", "ckpt_sha256", "code_tag", "family", "variant", "seed", "set"): assert k in d, f"provenance field {k} missing"
    assert str(d["variant"]) == variant and int(d["seed"]) == seed and str(d["set"]) == set_name, "file stamp differs from its path"
    shp = {"fno_p": {"pred": (n, T, 4), "pred_win": (n, 101, 4)}, "don": {"pred": (n, T, 4)}, "gp": {"mean": (n, T, 4)},
           "fno_d": {"mean": (n, T, 4), "std": (n, T, 4), "q": (n, T, 4, 4), "mean_win": (n, 101, 4), "std_win": (n, 101, 4), "q_win": (n, 101, 4, 4)},
           "fno_q": {"q": (n, T, 5, 4), "q_win": (n, 101, 5, 4)}}[variant]
    if variant == "gp" and seed == 0 and set_name != "train": shp["std"] = (n, T, 4)
    for k, s in shp.items():
        assert k in d, f"array {k} missing"; assert d[k].shape == s, f"{k} has shape {d[k].shape}, expected {s}"; assert np.isfinite(d[k]).all(), f"{k} not finite"
    return d
def load_pred(family, variant, seed, set_name, root=None, check=True, labels=None):
    z = np.load(pred_path(family, variant, seed, set_name, root)); d = {k: z[k] for k in z.files}
    if check: validate(d, labels if labels is not None else load_labels(family, set_name, root), variant, seed, set_name)
    d["point"] = point_prediction(variant, d); return d
