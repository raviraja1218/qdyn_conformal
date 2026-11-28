"""Phase 6 data guard. The only Phase 6 module allowed to touch labels or predictions.

Views (name -> stored set, number of time points read):
  tcal (tcal, 101)   trust-signal calibration, tau <= 5
  test_id (test, 101) ID test, tau <= 5
  S1 (test, 201)     time shift, read to tau = 10
  S2, S2N18, S3, S4a, S4b (101)
train, val, ccal, pilot and the raw name 'test' are refused.
"""
import numpy as np

FAMILIES = ("tfim", "lfim", "xxz")
VARIANTS = ("fno_p", "fno_d", "fno_q", "don", "gp")
OBS = ("m_z", "m_x", "c_zz", "e")
VIEWS = {
    "tcal": ("tcal", 101), "test_id": ("test", 101), "S1": ("test", 201),
    "S2": ("S2", 101), "S2N18": ("S2N18", 101), "S3": ("S3", 101),
    "S4a": ("S4a", 101), "S4b": ("S4b", 101),
}
CAL_VIEWS = ("tcal",)
EVAL_VIEWS = ("test_id", "S1", "S2", "S2N18", "S3", "S4a", "S4b")
FORBIDDEN_SETS = ("train", "val", "ccal", "pilot")
_ROWKEYS = ("ids", "obs", "N", "kind", "cell", "s3_region", "params")


def _check(family, variant, view):
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if view in FORBIDDEN_SETS:
        raise PermissionError(f"Phase 6 may not read set {view!r}")
    if view == "test":
        raise PermissionError("Phase 6 may not read the raw set 'test'; use view 'test_id' (tau<=5) or 'S1' (to tau=10)")
    if view not in VIEWS:
        raise PermissionError(f"unknown Phase 6 view {view!r}; allowed: {sorted(VIEWS)}")


def load_labels_p6(family, view):
    """Keys: ids, obs (n,T,4), times (T,), N, kind, cell, s3_region, params."""
    _check(family, None, view)
    from qdata.pred_loader import load_labels
    stored, tmax = VIEWS[view]
    full = load_labels(family, stored)
    if full["obs"].shape[1] < tmax:
        raise AssertionError(f"{view}: labels have {full['obs'].shape[1]} time points, need {tmax}")
    out = dict(full)
    out["obs"] = full["obs"][:, :tmax].astype(np.float64)
    out["times"] = full["times"][:tmax]
    return out


def e0_known(lab):
    """Energy density of the initial state, read at t = 0 only (known at inference, Amendment 1 section 6c)."""
    return lab["obs"][:, 0, 3].copy()


def load_p6(family, variant, seed, view):
    """Validated predictions cut to the view. Returns ids, y (n,T,4), point (n,T,4);
    fno_d: std, q; fno_q: q (point = median head); gp: std for seed 0 only."""
    _check(family, variant, view)
    from qdata.pred_loader import load_pred, quantiles, _cat
    stored, tmax = VIEWS[view]
    lab = load_labels_p6(family, view)
    from qdata.pred_loader import load_labels
    full = load_labels(family, stored)
    d = load_pred(family, variant, seed, stored, labels=full)
    out = {"ids": d["ids"], "y": lab["obs"], "point": d["point"][:, :tmax]}
    if variant == "fno_d":
        out["std"] = _cat(d["std_win"], d["std"])[:, :tmax]
        out["q"] = quantiles(variant, d)[:, :tmax]
    elif variant == "fno_q":
        out["q"] = quantiles(variant, d)[:, :tmax]
    elif variant == "gp" and "std" in d:
        out["std"] = d["std"].astype(np.float64)[:, :tmax]
    for k, v in out.items():
        if k != "ids" and v.shape[1] != tmax:
            raise AssertionError(f"{k} has {v.shape[1]} time points, expected {tmax}")
    return out
