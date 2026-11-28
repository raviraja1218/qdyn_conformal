"""Guarded Phase 4 data access (design item G10).

Phase 4 may read only `ccal`, `test`, `val` and `pilot`; for `pilot` only the
subsets `ccal`, `val`, `test` (never the pilot tcal, train or shift subsets).
Only the first 101 time points (tau in [0, 5]) and only the FNO window-pass arrays
are returned (no splice at tau = 5). Everything else raises PermissionError
before any file is opened. This is the ONLY Phase 4 module allowed to import
qdata/simulation code.
"""
import numpy as np

ALLOWED_SETS = ("ccal", "test", "val", "pilot")
ALLOWED_PILOT_SUBSETS = ("ccal", "val", "test")
FORBIDDEN_SETS = ("train", "tcal", "S2", "S2N18", "S3", "S4a", "S4b")
T5 = 101  # tau in [0, 5], step 0.05
FAMILIES = ("tfim", "lfim", "xxz")
VARIANTS = ("fno_p", "fno_d", "fno_q", "don", "gp")
FNO_D_LEVELS = (0.025, 0.05, 0.95, 0.975)
FNO_Q_LEVELS = (0.025, 0.05, 0.5, 0.95, 0.975)
_ROWKEYS = ("ids", "obs", "N", "kind", "cell", "s3_region", "params", "pilot_set")


def _check(family, variant, set_name, subset):
    if set_name not in ALLOWED_SETS:
        raise PermissionError(f"Phase 4 may not read set {set_name!r}; allowed: {ALLOWED_SETS}")
    if set_name == "pilot":
        if subset not in ALLOWED_PILOT_SUBSETS:
            raise PermissionError(f"pilot subset {subset!r} not allowed; allowed: {ALLOWED_PILOT_SUBSETS}")
    elif subset is not None:
        raise PermissionError("subset is only valid for the pilot set")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")


def _rows(full, set_name, subset):
    if set_name != "pilot":
        return None
    m = np.asarray(full["pilot_set"]).astype(str) == subset
    if not m.any():
        raise AssertionError(f"pilot subset {subset!r} is empty")
    return m


def load_labels5(family, set_name, subset=None):
    """Labels cut to tau <= 5. Keys: ids, obs (n,101,4), times, N, kind, cell, s3_region, params."""
    _check(family, None, set_name, subset)
    from qdata.pred_loader import load_labels  # lazy: keeps this module importable without the repo
    full = load_labels(family, set_name)
    m = _rows(full, set_name, subset)
    out = {}
    for k, v in full.items():
        out[k] = v[m] if (m is not None and k in _ROWKEYS) else v
    out["obs"] = out["obs"][:, :T5]
    out["times"] = full["times"][:T5]
    if out["obs"].shape[1] != T5:
        raise AssertionError("labels have fewer than 101 time points")
    return out


def load_p4(family, variant, seed, set_name, subset=None):
    """Validated predictions, window pass only, first 101 points (seed = index 0..9).

    Returns dict: point (n,101,4); optional std (n,101,4), q (n,101,L,4) with levels
    FNO_D_LEVELS (fno_d) or FNO_Q_LEVELS (fno_q); y (n,101,4) labels; ids.
    GP std exists for seed 0 only. FNO-Q point = median head.
    """
    _check(family, variant, set_name, subset)
    from qdata.pred_loader import load_labels, load_pred
    full = load_labels(family, set_name)
    d = load_pred(family, variant, seed, set_name, labels=full)  # validates ids, grid, provenance
    m = _rows(full, set_name, subset)
    out = {"ids": d["ids"], "y": full["obs"][:, :T5].astype(np.float64)}
    if variant == "fno_p":
        out["point"] = d["pred_win"].astype(np.float64)
    elif variant == "fno_d":
        out["point"] = d["mean_win"].astype(np.float64)
        out["std"] = d["std_win"].astype(np.float64)
        out["q"] = d["q_win"].astype(np.float64)
    elif variant == "fno_q":
        out["q"] = d["q_win"].astype(np.float64)
        out["point"] = out["q"][:, :, 2, :]
    elif variant == "don":
        out["point"] = d["pred"][:, :T5].astype(np.float64)
    else:  # gp
        out["point"] = d["mean"][:, :T5].astype(np.float64)
        if "std" in d:
            out["std"] = d["std"][:, :T5].astype(np.float64)
    for k in list(out):
        if m is not None:
            out[k] = out[k][m]
        if k != "ids" and out[k].shape[1] != T5:
            raise AssertionError(f"{k} has {out[k].shape[1]} time points, expected {T5}")
    return out


INTERFACE_SETS = ("S3",)


def load_interface_points(family, seed, set_name="S3"):
    """Phase 5 readiness only (step 4.5): FNO-P window-pass POINT predictions of one shift set, no labels, tau <= 5.

    Returns an array (n, 101, 4). The caller may check shapes and finiteness only; no coverage or width from it may
    enter a Phase 4 table. Any other shift set raises PermissionError.
    """
    if set_name not in INTERFACE_SETS:
        raise PermissionError(f"interface check is limited to {INTERFACE_SETS}, got {set_name!r}")
    _check(family, "fno_p", "val", None)  # validates family and variant only
    from qdata.pred_loader import load_pred
    d = load_pred(family, "fno_p", seed, set_name, check=False)
    return np.asarray(d["pred_win"])[:, :T5].astype(np.float64)
