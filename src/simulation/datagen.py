"""Trajectory sampling per set, packing to arrays, and writing stamped .npz files."""
import json, os, subprocess, datetime, platform
from pathlib import Path
import numpy as np, scipy
from .config import ROOT, config_hash, time_grid
from .core import simulate
from .sampling import sample_params, sample_angles, ID_KINDS

PAD = 18
FAMILY_ID = {"tfim": 0, "lfim": 1, "xxz": 2}
SET_ID = {"train": 0, "val": 1, "ccal": 2, "tcal": 3, "test": 4,
          "S2": 5, "S2N18": 6, "S3": 7, "S4a": 8, "S4b": 9}
STAGE_ID = {"pilot": 0, "full": 1}          # pilot and full seeds can never collide
PARAM_KEYS = ["J", "hx", "hz", "delta"]
ID_SETS = ["train", "val", "ccal", "tcal", "test"]
PILOT_PLAN = {"train": list(range(100)), "val": list(range(20)), "ccal": list(range(20)),
              "tcal": list(range(20)), "test": list(range(20)),
              "S2": [0, 1, 2, 3, 4, 300], "S2N18": [0],
              "S3": list(range(6)), "S4a": list(range(5)), "S4b": list(range(5))}


def set_points(cfg, set_name):
    return cfg["time"]["window_points"].get(set_name, cfg["time"]["n_points"])


def full_counts(cfg):
    c = cfg["counts"]; n = c["n_id_per_family"]; out = {}
    for s in ID_SETS:
        v = n * c["id_fractions"][s]
        assert abs(v - round(v)) < 1e-6 and round(v) % 3 == 0, f"{s}: {v} not stratifiable"
        out[s] = int(round(v))
    sc = c["shift_counts"]
    out["S2"] = sc["S2_N14"] + sc["S2_N16"]
    out["S3"], out["S4a"], out["S4b"] = sc["S3"], sc["S4a"], sc["S4b"]
    if c["include_N18"]:
        out["S2N18"] = sc["S2_N18"]
    return out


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
        N = sizes["shift"][0] if index < cfg["counts"]["shift_counts"]["S2_N14"] else sizes["shift"][1]
    elif set_name == "S2N18":
        N = sizes["extra_shift"][0]
    else:
        N = sizes["in_dist"][index % len(sizes["in_dist"])]
    region = None
    if set_name == "S3":
        region = index % len(cfg["families"][family]["s3"])
    params = sample_params(family, rng, cfg, region)
    if set_name == "S4a":
        kind = "sphere"
    elif set_name == "S4b":
        kind = "domainwall"
    else:
        mix = cfg["init"]["id_mix"]
        kind = str(rng.choice(ID_KINDS, p=[mix[k] for k in ID_KINDS]))
    theta, phi = sample_angles(kind, N, rng, cfg)
    return dict(family=family, N=N, params=params, theta=theta, phi=phi, kind=kind,
                region=-1 if region is None else region)


def cell_id(family, params, cfg):
    bins = cfg["cell_bins"][family]; parts = []
    for k, (lo, hi) in cfg["families"][family]["params"].items():
        nb, x = bins[k], params[k]
        b = int(np.floor((x - lo) / (hi - lo) * nb))
        if lo <= x <= hi:
            b = min(max(b, 0), nb - 1)
        parts.append(f"{k}{b}")
    return "|".join(parts)


def generate_set(stage, family, set_name, indices, cfg):
    times = time_grid(cfg)[: set_points(cfg, set_name)]
    ids, idx, Ns, P, TH, PH, MK, OBS, NE, CELL, KIND, REG = ([] for _ in range(12))
    for i in indices:
        pb = sample_problem(set_name, family, i, cfg, stage)
        r = simulate(pb, times)
        N = pb["N"]
        th = np.zeros(PAD); ph = np.zeros(PAD); mk = np.zeros(PAD, bool)
        th[:N] = pb["theta"]; ph[:N] = pb["phi"]; mk[:N] = True
        ids.append(f"{stage}-{family}-{set_name}-{i:06d}"); idx.append(i); Ns.append(N)
        P.append([pb["params"].get(k, np.nan) for k in PARAM_KEYS])
        TH.append(th); PH.append(ph); MK.append(mk); OBS.append(r["obs"])
        NE.append(r["norm_err"].max()); CELL.append(cell_id(family, pb["params"], cfg))
        KIND.append(pb["kind"]); REG.append(pb["region"])
    return dict(traj_id=np.array(ids), index=np.array(idx), N=np.array(Ns, dtype=np.int16),
                params=np.array(P), theta=np.array(TH), phi=np.array(PH), mask=np.array(MK),
                obs=np.array(OBS), norm_err_max=np.array(NE), cell_id=np.array(CELL),
                init_kind=np.array(KIND), s3_region=np.array(REG, dtype=np.int8))


def write_set(path, arrays, cfg, stage, family, set_name, extra=None):
    times = time_grid(cfg)[: set_points(cfg, set_name)]
    commit, dirty = code_state()
    prov = dict(simulator_commit=commit, code_dirty=dirty, config_sha256=config_hash(),
                master_seed=cfg["seed"]["master"], stage=stage, stage_id=STAGE_ID[stage],
                family=family, set=set_name, spawn_key_layout="(stage,family,set,index)",
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                tolerances=cfg["tolerances"], python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                solver="scipy.sparse.linalg.expm_multiply (Al-Mohy-Higham), chunk 25, double precision",
                boundary_conditions="open", units="J=1, hbar=1, Pauli operators, tau=J*t")
    if extra:
        prov.update(extra)
    path = Path(path); tmp = str(path)[:-4] + "_tmp.npz"
    np.savez(tmp, **arrays, times=times, provenance=np.array(json.dumps(prov)))
    os.replace(tmp, path)
