"""Trajectory sampling per set, packing to arrays, and writing stamped .npz files."""
import json, os, subprocess, datetime, platform
from pathlib import Path
import numpy as np, scipy
from .config import ROOT, config_hash
from .core import simulate
from .sampling import sample_params, sample_angles

PAD = 18
FAMILY_ID = {"tfim": 0, "lfim": 1, "xxz": 2}
SET_ID = {"iid": 0, "S2": 1, "S3": 2, "S4a": 3, "S4b": 4}
STAGE_ID = {"pilot": 0, "full": 1}          # pilot and full seeds can never collide
PARAM_KEYS = ["J", "h", "g", "delta"]
KIND = {"iid": "cap", "S2": "cap", "S3": "cap", "S4a": "sphere", "S4b": "domainwall"}


def code_state():
    def run(*a):
        return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()
    return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain", "--", "src", "configs"))


def traj_rng(master, stage, family, set_name, index):
    key = (STAGE_ID[stage], FAMILY_ID[family], SET_ID[set_name], int(index))
    return np.random.default_rng(np.random.SeedSequence(entropy=master, spawn_key=key))


def sample_problem(set_name, family, index, cfg, stage):
    rng = traj_rng(cfg["seed"]["master"], stage, family, set_name, index)
    sizes = cfg["sizes"]
    if set_name == "S2":
        N = sizes["shift"][0] if index < cfg["counts_per_family"]["S2_N14"] else sizes["shift"][1]
    else:
        N = sizes["in_dist"][index % len(sizes["in_dist"])]
    params = sample_params(family, rng, cfg, "s3" if set_name == "S3" else "train")
    if set_name == "S4a":                      # full-sphere states, at least half the sites outside the cap
        cap = np.deg2rad(cfg["init"]["cap_polar_max_deg"])
        while True:
            theta, phi = sample_angles("sphere", N, rng, cfg)
            if np.mean(theta > cap) >= 0.5:
                break
    elif set_name == "S4b":                    # domain wall at a random bond, random orientation
        pos = int(rng.integers(1, N)); a, b = (0.0, np.pi) if rng.random() < 0.5 else (np.pi, 0.0)
        theta = np.where(np.arange(N) < pos, a, b); phi = np.zeros(N)
    else:
        theta, phi = sample_angles(KIND[set_name], N, rng, cfg)
    return dict(family=family, N=N, params=params, theta=theta, phi=phi, kind=set_name)


def cell_id(family, params, cfg, nbins=10):
    parts = []
    for k, (lo, hi) in cfg["families"][family]["params"].items():
        b = int(np.floor((params[k] - lo) / (hi - lo) * nbins))
        if lo <= params[k] <= hi:
            b = min(max(b, 0), nbins - 1)
        parts.append(f"{k}{b}")
    return "|".join(parts)


def generate_set(stage, family, set_name, n, cfg, times, start=0):
    ids, idx, Ns, P, TH, PH, MK, OBS, NE, CELL = ([] for _ in range(10))
    for i in range(start, start + n):
        pb = sample_problem(set_name, family, i, cfg, stage)
        r = simulate(pb, times)
        N = pb["N"]
        th = np.zeros(PAD); ph = np.zeros(PAD); mk = np.zeros(PAD, bool)
        th[:N] = pb["theta"]; ph[:N] = pb["phi"]; mk[:N] = True
        ids.append(f"{stage}-{family}-{set_name}-{i:05d}"); idx.append(i); Ns.append(N)
        P.append([pb["params"].get(k, np.nan) for k in PARAM_KEYS])
        TH.append(th); PH.append(ph); MK.append(mk); OBS.append(r["obs"])
        NE.append(r["norm_err"].max()); CELL.append(cell_id(family, pb["params"], cfg))
    return dict(traj_id=np.array(ids), index=np.array(idx), N=np.array(Ns, dtype=np.int16),
                params=np.array(P), theta=np.array(TH), phi=np.array(PH), mask=np.array(MK),
                obs=np.array(OBS), norm_err_max=np.array(NE), cell_id=np.array(CELL))


def write_set(path, arrays, cfg, times, stage, family, set_name):
    commit, dirty = code_state()
    prov = dict(simulator_commit=commit, code_dirty=dirty, config_sha256=config_hash(),
                master_seed=cfg["seed"]["master"], stage=stage, stage_id=STAGE_ID[stage],
                family=family, set=set_name, spawn_key_layout="(stage,family,set,index)",
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                tolerances=cfg["tolerances"], python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__)
    path = Path(path); tmp = str(path)[:-4] + "_tmp.npz"
    np.savez(tmp, **arrays, times=times, provenance=np.array(json.dumps(prov)))
    os.replace(tmp, path)
