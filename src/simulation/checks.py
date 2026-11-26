"""Physical-validity checks for stored trajectory files."""
import json
import numpy as np
from .config import time_grid
from .datagen import PARAM_KEYS, STAGE_ID

REQ = ["simulator_commit", "code_dirty", "config_sha256", "master_seed", "stage", "family",
       "set", "created_utc", "tolerances"]


def energy_bound(family, N, p):
    J = abs(p["J"])
    if family == "tfim":
        s = (N - 1) * J + N * abs(p["h"])
    elif family == "lfim":
        s = (N - 1) * J + N * abs(p["h"]) + N * abs(p["g"])
    else:
        s = (N - 1) * J * (2 + abs(p["delta"]))
    return s / N


def check_file(path, cfg):
    tol = cfg["tolerances"]
    z = np.load(path)
    prov = json.loads(str(z["provenance"]))
    fam = prov["family"]
    time_ok = bool(z["times"].shape == (cfg["time"]["n_points"],)
                   and np.allclose(z["times"], time_grid(cfg), rtol=0, atol=1e-12))
    info = dict(file=path.name, family=fam, set=prov["set"], n=len(z["N"]), time_ok=time_ok,
                prov_ok=all(k in prov for k in REQ), code_clean=not prov.get("code_dirty", True),
                stage_ok=(prov["stage"] == "pilot" and prov["stage_id"] == STAGE_ID["pilot"]
                          and all(str(t).startswith("pilot-") for t in z["traj_id"])))
    rows = []
    for i in range(len(z["N"])):
        N = int(z["N"][i]); p = dict(zip(PARAM_KEYS, z["params"][i])); obs = z["obs"][i]
        th, ph = z["theta"][i][:N], z["phi"][i][:N]
        init = np.array([np.cos(th).mean(), (np.sin(th) * np.cos(ph)).mean(),
                         (np.cos(th[:-1]) * np.cos(th[1:])).mean()])
        drift = float(np.abs(obs[:, 3] - obs[0, 3]).max())
        mz_rng = float(np.ptp(obs[:, 0]))
        r = dict(traj_id=str(z["traj_id"][i]), family=fam, set=prov["set"], N=N,
                 finite=bool(np.isfinite(obs).all()),
                 bounds=bool(np.abs(obs[:, :3]).max() <= 1 + 1e-9
                             and np.abs(obs[:, 3]).max() <= energy_bound(fam, N, p) + 1e-9),
                 energy_drift=drift, norm_err=float(z["norm_err_max"][i]),
                 init_err=float(np.abs(obs[0, :3] - init).max()), mz_range=mz_rng,
                 padding_ok=bool(z["mask"][i].sum() == N and not z["theta"][i][N:].any()))
        r["energy_ok"] = drift <= tol["energy_drift"]
        r["norm_ok"] = r["norm_err"] <= tol["norm"]
        r["init_ok"] = r["init_err"] <= 1e-12
        r["mz_const_ok"] = (mz_rng <= tol["conserved"]) if fam == "xxz" else True
        r["all_ok"] = all(r[k] for k in ["finite", "bounds", "energy_ok", "norm_ok", "init_ok",
                                         "mz_const_ok", "padding_ok"])
        rows.append(r)
    return rows, info
