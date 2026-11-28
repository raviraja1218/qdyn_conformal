"""Apply stored Phase 4 conformal parameters to shifted predictions (design items P3, P4).

A stored file holds q with shape (partitions 201, seeds 10, observables 4, time 101) and, for MC-sim,
sigma (seeds, observables, time). Beyond tau = 5 every vector is extended by repeating its last element.
The band itself is always built by uncertainty.conformal.apply_band.
"""
from pathlib import Path

import numpy as np

from uncertainty import conformal as C

INTERVALS = Path("data/predictions/intervals")


def atag(alpha):
    return f"a{int(round(alpha * 1000)):03d}"


def predictor_of(method):
    return "fno_q" if method.startswith("cqr") else "fno_p"


def param_path(family, method, alpha, predictor=None, root=INTERVALS):
    predictor = predictor or predictor_of(method)
    return Path(root) / family / f"conformal_{predictor}_{method}_{atag(alpha)}.npz"


def load_store(family, method, alpha, predictor=None, root=INTERVALS):
    return C.load_params(param_path(family, method, alpha, predictor, root))


def extend_last(v, T):
    """Repeat the last element along the last axis out to length T."""
    v = np.asarray(v)
    n = v.shape[-1]
    if n > T:
        raise ValueError(f"cannot shorten a vector of {n} points to {T}")
    if n == T:
        return v
    return np.concatenate([v, np.repeat(v[..., -1:], T - n, axis=-1)], axis=-1)


def slice_params(Z, part, seed, obs, T):
    """Parameter dict of one (partition, seed, observable), extended to T time points."""
    kind = str(Z["kind"])
    p = {"kind": np.str_(kind), "q": extend_last(np.asarray(Z["q"])[part, seed, obs], T)}
    if kind == "scaled":
        p["sigma"] = extend_last(np.asarray(Z["sigma"])[seed, obs], T)
    else:
        p["sigma"] = np.ones(T)
    return p


def band_from_store(Z, part, seed, obs, T, yhat=None, qlo=None, qhi=None):
    """(lo, hi), each (n, T). yhat for abs/scaled kinds, qlo/qhi (interval heads) for cqr."""
    p = slice_params(Z, part, seed, obs, T)
    ref = yhat if yhat is not None else qlo
    if ref.shape[1] != T:
        raise ValueError(f"prediction has {ref.shape[1]} time points, expected {T}")
    return C.apply_band(p, yhat=yhat, qlo=qlo, qhi=qhi)
