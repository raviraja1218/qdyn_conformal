import itertools
import numpy as np

KINDS = ["cap", "sphere", "domainwall", "neel"]


def _ranges(family, cfg, region):
    r = {k: tuple(v) for k, v in cfg["families"][family]["params"].items()}
    if region == "s3":
        r.update({k: tuple(v) for k, v in cfg["s3"][family].items()})
    return r


def sample_params(family, rng, cfg, region="train"):
    p = {"J": cfg["J"]}
    for k, (lo, hi) in _ranges(family, cfg, region).items():
        p[k] = float(rng.uniform(lo, hi))
    return p


def corner_params(family, cfg):
    r = _ranges(family, cfg, "train")
    keys = list(r)
    return [dict(J=cfg["J"], **dict(zip(keys, c))) for c in itertools.product(*[r[k] for k in keys])]


def sample_angles(kind, N, rng, cfg):
    cmax = np.cos(np.deg2rad(cfg["init"]["cap_polar_max_deg"]))
    if kind == "cap":
        theta = np.arccos(rng.uniform(cmax, 1.0, N)); phi = rng.uniform(0, 2 * np.pi, N)
    elif kind == "sphere":   # step 2.3 adds rejection of states inside the cap for S4a
        theta = np.arccos(rng.uniform(-1.0, 1.0, N)); phi = rng.uniform(0, 2 * np.pi, N)
    elif kind == "domainwall":
        theta = np.where(np.arange(N) < N // 2, 0.0, np.pi); phi = np.zeros(N)
    elif kind == "neel":
        theta = np.where(np.arange(N) % 2 == 0, 0.0, np.pi); phi = np.zeros(N)
    else:
        raise ValueError(kind)
    return theta, phi


def make_problems(family, N, n, seed, cfg):
    """Corner parameter points first, then random ones; initial-state kinds cycle through all four."""
    rng = np.random.default_rng(seed)
    plist = corner_params(family, cfg)
    while len(plist) < n:
        plist.append(sample_params(family, rng, cfg))
    out = []
    for i, p in enumerate(plist[:n]):
        kind = KINDS[i % len(KINDS)]
        th, ph = sample_angles(kind, N, rng, cfg)
        out.append(dict(family=family, N=N, params=p, theta=th, phi=ph, kind=kind))
    return out
