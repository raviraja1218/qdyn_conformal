"""Physical-validity and design-conformance checks for stored trajectory files."""
import json
import numpy as np
from .config import time_grid
from .datagen import PARAM_KEYS, set_points

REQ = ["simulator_commit", "code_dirty", "config_sha256", "master_seed", "stage", "family", "set",
       "created_utc", "tolerances", "solver", "boundary_conditions"]


def energy_bound(family, N, p):
    J = abs(p["J"])
    if family == "tfim":
        s = (N - 1) * J + N * abs(p["hx"])
    elif family == "lfim":
        s = (N - 1) * J + N * abs(p["hx"]) + N * abs(p["hz"])
    else:
        s = (N - 1) * J * (2 + abs(p["delta"])) + N * abs(p["hz"])
    return s / N


def _in_id(fam, p, cfg):
    return all(lo - 1e-12 <= p[k] <= hi + 1e-12 for k, (lo, hi) in cfg["families"][fam]["params"].items())


def _in_env(fam, p, cfg):
    ok = True
    for k, (lo, hi) in cfg["families"][fam]["params"].items():
        lo_e, hi_e = lo, hi
        for reg in cfg["families"][fam]["s3"]:
            for k2, (a, b) in reg.items():
                if k2 == "hz_abs" and k == "hz":
                    lo_e, hi_e = min(lo_e, -b), max(hi_e, b)
                elif k2 == k:
                    hi_e = max(hi_e, b)
        ok = ok and (lo_e - 1e-12 <= p[k] <= hi_e + 1e-12)
    return bool(ok)


def _bits(th):
    z = bool(np.all(np.isclose(th, 0.0) | np.isclose(th, np.pi)))
    return z, (int(np.sum((th[1:] > 1) != (th[:-1] > 1))) if z else -1)


def design_ok(set_name, fam, N, p, th, ph, cfg):
    sz = cfg["sizes"]
    n_ok = (N in sz["shift"]) if set_name == "S2" else (N in sz["extra_shift"]) if set_name == "S2N18" \
        else (N in sz["in_dist"])
    p_ok = (_in_env(fam, p, cfg) and not _in_id(fam, p, cfg)) if set_name == "S3" else _in_id(fam, p, cfg)
    z, trans = _bits(th)
    plus = bool(np.allclose(th, np.pi / 2) and np.allclose(ph, 0.0))
    if set_name == "S4a":
        s_ok = (not z) and (not plus)
    elif set_name == "S4b":
        s_ok = z and trans == 1
    else:                                   # ID families: Z bitstring (not a single wall), |+>, or Neel
        s_ok = (z and trans != 1) or plus
    return bool(n_ok and p_ok and s_ok)


def check_file(path, cfg, stage="pilot"):
    tol = cfg["tolerances"]
    z = np.load(path)
    prov = json.loads(str(z["provenance"]))
    fam, sname = prov["family"], prov["set"]
    npts = set_points(cfg, sname)
    time_ok = bool(z["times"].shape == (npts,)
                   and np.allclose(z["times"], time_grid(cfg)[:npts], rtol=0, atol=1e-12))
    shape_ok = bool(z["obs"].shape[1:] == (npts, 4))
    info = dict(file=path.name, family=fam, set=sname, n=len(z["N"]), time_ok=time_ok, shape_ok=shape_ok,
                prov_ok=all(k in prov for k in REQ), code_clean=not prov.get("code_dirty", True),
                stage_ok=bool(prov["stage"] == stage and all(str(t).startswith(stage + "-") for t in z["traj_id"])))
    rows = []
    for i in range(len(z["N"])):
        N = int(z["N"][i]); p = dict(zip(PARAM_KEYS, z["params"][i])); obs = z["obs"][i]
        th, ph = z["theta"][i][:N], z["phi"][i][:N]
        init = np.array([np.cos(th).mean(), (np.sin(th) * np.cos(ph)).mean(),
                         (np.cos(th[:-1]) * np.cos(th[1:])).mean()])
        drift = float(np.abs(obs[:, 3] - obs[0, 3]).max() / max(abs(obs[0, 3]), tol["energy_floor"]))
        mz_rng = float(np.ptp(obs[:, 0]))
        r = dict(traj_id=str(z["traj_id"][i]), family=fam, set=sname, N=N,
                 finite=bool(np.isfinite(obs).all()),
                 bounds=bool(np.abs(obs[:, :3]).max() <= 1 + 1e-9
                             and np.abs(obs[:, 3]).max() <= energy_bound(fam, N, p) + 1e-9),
                 energy_drift=drift, norm_err=float(z["norm_err_max"][i]),
                 init_err=float(np.abs(obs[0, :3] - init).max()), mz_range=mz_rng,
                 padding_ok=bool(z["mask"][i].sum() == N and not z["theta"][i][N:].any()),
                 design_ok=design_ok(sname, fam, N, p, th, ph, cfg))
        r["energy_ok"] = drift <= tol["energy_drift"]
        r["norm_ok"] = r["norm_err"] <= tol["norm"]
        r["init_ok"] = r["init_err"] <= 1e-12
        r["mz_const_ok"] = (mz_rng <= tol["conserved"]) if fam == "xxz" else True
        r["all_ok"] = all(r[k] for k in ["finite", "bounds", "energy_ok", "norm_ok", "init_ok",
                                         "mz_const_ok", "padding_ok", "design_ok"])
        rows.append(r)
    return rows, info
