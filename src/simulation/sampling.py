import itertools
import numpy as np

ID_KINDS = ["zbits", "plus", "neel"]
KINDS = ["zbits", "plus", "neel", "sphere", "domainwall"]


def _oc(rng, lo, hi):
    """Uniform on the half-open interval (lo, hi]."""
    return float(hi - rng.random() * (hi - lo))


def sample_params(family, rng, cfg, region=None):
    fam = cfg["families"][family]
    p = {"J": cfg["J"]}
    for k, (lo, hi) in fam["params"].items():
        p[k] = float(rng.uniform(lo, hi))
    if region is not None:                       # S3: override the held-out axis only
        for k, (lo, hi) in fam["s3"][region].items():
            if k == "hz_abs":
                p["hz"] = float(rng.choice([-1.0, 1.0])) * _oc(rng, lo, hi)
            else:
                p[k] = _oc(rng, lo, hi)
    return p


def corner_params(family, cfg):
    r = cfg["families"][family]["params"]
    keys = list(r)
    return [dict(J=cfg["J"], **dict(zip(keys, c))) for c in itertools.product(*[r[k] for k in keys])]


def _is_single_wall(bits):
    return int(np.sum(bits[1:] != bits[:-1])) == 1


def sample_angles(kind, N, rng, cfg):
    phi = np.zeros(N)
    if kind == "zbits":                          # uniform bitstrings, single domain walls excluded
        while True:
            bits = rng.integers(0, 2, N)
            if not _is_single_wall(bits):
                break
        theta = bits * np.pi
    elif kind == "plus":
        theta = np.full(N, np.pi / 2)
    elif kind == "neel":
        bits = (np.arange(N) + int(rng.integers(0, 2))) % 2
        theta = bits * np.pi
    elif kind == "sphere":                       # uniform on the Bloch sphere
        theta = np.arccos(rng.uniform(-1.0, 1.0, N)); phi = rng.uniform(0, 2 * np.pi, N)
    elif kind == "domainwall":
        pos = int(rng.integers(1, N)); flip = int(rng.integers(0, 2))
        bits = ((np.arange(N) >= pos).astype(int) + flip) % 2
        theta = bits * np.pi
    else:
        raise ValueError(kind)
    return theta.astype(float), phi


def make_problems(family, N, n, seed, cfg):
    """Corner parameter points first, then random ones; initial-state kinds cycle through all five."""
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
