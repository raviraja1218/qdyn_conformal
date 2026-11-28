"""Evaluation of all six conformal methods for one observable (reused by steps 4.1 and 4.3)."""
from . import conformal as C, heuristics as H, metrics as M
from .p4data import FNO_Q_LEVELS


def natural_coverage_key(method):
    return "cov_sim" if method.endswith("sim") else "cov_pw"


def conformal_eval(alpha, y_cal, yh_cal, q_cal, y_te, yh_te, q_te, sigma, bins):
    """All arrays are for ONE observable: y, yh (n, T); q (n, T, 5) FNO-Q heads at FNO_Q_LEVELS.
    Returns {method: dict(cov_pw, cov_sim, width, score, k)}."""
    ql_c, qh_c = H.quantile_interval(q_cal, FNO_Q_LEVELS, alpha)
    ql_t, qh_t = H.quantile_interval(q_te, FNO_Q_LEVELS, alpha)
    out = {}
    for m in C.METHODS:
        if m.startswith("cqr"):
            p = C.fit_band(m, alpha, y_cal, qlo=ql_c, qhi=qh_c)
            lo, hi = C.apply_band(p, qlo=ql_t, qhi=qh_t)
        else:
            p = C.fit_band(m, alpha, y_cal, yh_cal, sigma=sigma, bins=bins)
            lo, hi = C.apply_band(p, yhat=yh_te)
        out[m] = dict(cov_pw=M.coverage_pointwise(y_te, lo, hi), cov_sim=M.coverage_simultaneous(y_te, lo, hi),
                      width=M.mean_width(lo, hi), score=M.interval_score(y_te, lo, hi, alpha), k=int(p["k"]))
    return out
