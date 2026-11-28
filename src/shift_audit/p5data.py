"""Guarded Phase 5 data access (design item P14).

Phase 5 may read:
  - calibration sets `ccal` and `val`: labels and predictions cut to tau <= 5 (101 points);
  - `test` and the shift sets S2, S2N18, S3, S4a, S4b: labels and predictions to tau <= 10 (201 points);
  - the pilot subsets ccal, val, test (code tests only, cut to tau <= 5).
It never reads `tcal` or `train` (nor the pilot tcal/train/shift subsets). Anything else raises
PermissionError before any file is opened. This is the ONLY Phase 5 module allowed to import qdata code.
FNO variants return the spliced trajectory of Amendment 4d (window pass to tau = 5, extended pass after).
"""
import numpy as np

FAMILIES = ("tfim", "lfim", "xxz")
VARIANTS = ("fno_p", "fno_d", "fno_q", "don", "gp")
CAL_SETS = ("ccal", "val")
EVAL_SETS = ("test", "S2", "S2N18", "S3", "S4a", "S4b")
ALLOWED_SETS = CAL_SETS + EVAL_SETS + ("pilot",)
ALLOWED_PILOT_SUBSETS = ("ccal", "val", "test")
FORBIDDEN_SETS = ("train", "tcal")
T5, T10 = 101, 201
FNO_D_LEVELS = (0.025, 0.05, 0.95, 0.975)
FNO_Q_LEVELS = (0.025, 0.05, 0.5, 0.95, 0.975)
_ROWKEYS = ("ids", "obs", "N", "kind", "cell", "s3_region", "params", "pilot_set")
_COVARIATE_KEYS = ("ids", "N", "kind", "cell", "s3_region", "params")


def _check(family, variant, set_name, subset):
    if set_name in FORBIDDEN_SETS or set_name not in ALLOWED_SETS:
        raise PermissionError(f"Phase 5 may not read set {set_name!r}; allowed: {ALLOWED_SETS}")
    if set_name == "pilot":
        if subset not in ALLOWED_PILOT_SUBSETS:
            raise PermissionError(f"pilot subset {subset!r} not allowed; allowed: {ALLOWED_PILOT_SUBSETS}")
    elif subset is not None:
        raise PermissionError("subset is only valid for the pilot set")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")


def _tmax(set_name):
    return T10 if set_name in EVAL_SETS else T5


def _rows(full, set_name, subset):
    if set_name != "pilot":
        return None
    m = np.asarray(full["pilot_set"]).astype(str) == subset
    if not m.any():
        raise AssertionError(f"pilot subset {subset!r} is empty")
    return m


def _splice(win, ext):
    return np.concatenate([win.astype(np.float64), ext[:, win.shape[1]:].astype(np.float64)], 1)


def load_labels_p5(family, set_name, subset=None):
    """Labels; calibration sets and pilot cut to tau <= 5, evaluation sets to tau <= 10.
    Keys: ids, obs (n,T,4), times, N, kind, cell, s3_region, params."""
    _check(family, None, set_name, subset)
    from qdata.pred_loader import load_labels
    full = load_labels(family, set_name)
    m = _rows(full, set_name, subset)
    tmax = _tmax(set_name)
    out = {k: (v[m] if (m is not None and k in _ROWKEYS) else v) for k, v in full.items()}
    out["obs"] = out["obs"][:, :tmax]
    out["times"] = full["times"][:tmax]
    if out["obs"].shape[1] != tmax:
        raise AssertionError(f"{set_name}: labels have {out['obs'].shape[1]} time points, expected {tmax}")
    return out


def load_covariates(family, set_name, subset=None):
    """Covariates only (no observables, no labels): used for density-ratio weights."""
    lab = load_labels_p5(family, set_name, subset)
    return {k: lab[k] for k in _COVARIATE_KEYS if k in lab}


def load_p5(family, variant, seed, set_name, subset=None):
    """Validated predictions with labels cut as in load_labels_p5 (seed = index 0..9).
    Returns dict: ids, y (n,T,4), point (n,T,4); fno_d: std (n,T,4), q (n,T,4 levels,4);
    fno_q: q (n,T,5 levels,4) with point = median head; gp: std for seed 0 only."""
    _check(family, variant, set_name, subset)
    from qdata.pred_loader import load_labels, load_pred
    full = load_labels(family, set_name)
    d = load_pred(family, variant, seed, set_name, labels=full)  # validates ids, grid, provenance
    m = _rows(full, set_name, subset)
    tmax = _tmax(set_name)
    out = {"ids": d["ids"], "y": full["obs"].astype(np.float64)}
    if variant == "fno_p":
        out["point"] = d["point"]
    elif variant == "fno_d":
        out["point"] = d["point"]
        out["std"] = _splice(d["std_win"], d["std"])
        out["q"] = _splice(d["q_win"], d["q"])
    elif variant == "fno_q":
        out["q"] = _splice(d["q_win"], d["q"])
        out["point"] = out["q"][:, :, 2, :]
    elif variant == "don":
        out["point"] = d["pred"].astype(np.float64)
    else:
        out["point"] = d["mean"].astype(np.float64)
        if "std" in d:
            out["std"] = d["std"].astype(np.float64)
    for k in list(out):
        if m is not None:
            out[k] = out[k][m]
        if k != "ids":
            out[k] = out[k][:, :tmax]
            if out[k].shape[1] != tmax:
                raise AssertionError(f"{k} has {out[k].shape[1]} time points, expected {tmax}")
    return out
