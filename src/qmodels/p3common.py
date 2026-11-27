import os, math, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from qdata.loader import load_set

FAMS = {"tfim": 0, "lfim": 1, "xxz": 2}
OBS = ["m_z", "m_x", "c_zz", "e"]
OPEN_SETS = ("train", "val")          # the only sets Phase 3.1 to 3.3 may load
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_for(fam, model_id, idx):
    ss = np.random.SeedSequence(20261126, spawn_key=(3, FAMS[fam], model_id, idx))
    return int(ss.generate_state(1)[0] % (2**31 - 1))

def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False

# ---------- data adapter (detects arrays by shape; prints what it found) ----------
def _arrays(ts):
    out = {}
    for k in dir(ts):
        if k.startswith("_"): continue
        try: v = getattr(ts, k)
        except Exception: continue
        if isinstance(v, np.ndarray): out[k] = v
    return out

def adapt(ts, verbose=False):
    a = _arrays(ts)
    cand = [k for k, v in a.items() if v.ndim == 3 and v.shape[2] == 4]
    assert cand, f"no (n,T,4) array; arrays={ {k: v.shape for k, v in a.items()} }"
    ok = "observables" if "observables" in cand else cand[0]
    Y = a[ok]; n, T, _ = Y.shape
    def pick(shape, prefer):
        c = sorted([k for k, v in a.items() if v.shape == shape and v.dtype.kind == "f"],
                   key=lambda k: (prefer not in k, k))
        assert c, f"no float array of shape {shape}; arrays={ {k: v.shape for k, v in a.items()} }"
        return c[0]
    pk, ik = pick((n, 2), "feat"), pick((n, 6), "feat")
    nc = [k for k, v in a.items() if v.shape == (n,) and v.dtype.kind in 'iuf' and set(np.unique(v).astype(int)) <= set(range(8, 19))]
    nk = "N" if "N" in nc else nc[0]
    tc = [k for k, v in a.items() if v.ndim == 1 and v.shape[0] == T and v.dtype.kind == "f"]
    tk = "times" if "times" in tc else tc[0]
    if verbose: print(f"  obs={ok}{Y.shape} pfeat={pk} ifeat={ik} N={nk} times={tk}")
    return dict(Y=Y.astype(np.float64), pf=a[pk].astype(np.float64), inf=a[ik].astype(np.float64),
                N=a[nk].astype(int), times=a[tk].astype(np.float64))

def load_open(fam, name, verbose=False):
    assert name in OPEN_SETS, f"{name} is sealed or not open in 3.1"
    return adapt(load_set(fam, name), verbose)

def take(d, idx):
    return dict(Y=d["Y"][idx], pf=d["pf"][idx], inf=d["inf"][idx], N=d["N"][idx], times=d["times"])

def cond_raw(d, use_N):
    p = [d["pf"], d["inf"]] + ([(d["N"] / 18.0)[:, None]] if use_N else [])
    return np.concatenate(p, 1)

def make_stats(tr, use_N):
    c = cond_raw(tr, use_N)
    scale = np.maximum(np.sqrt((tr["Y"][:, :101] ** 2).mean((0, 1))), 1e-3)   # F5: floor 1e-3
    return dict(mu=c.mean(0), sd=c.std(0) + 1e-6, scale=scale, use_N=use_N)

def cond_std(d, st):
    return ((cond_raw(d, st["use_N"]) - st["mu"]) / st["sd"]).astype(np.float32)

# ---------- models ----------
class SpecConv(nn.Module):
    def __init__(s, w, m):
        super().__init__(); s.m = m
        s.wt = nn.Parameter((1.0 / (w * w)) * torch.rand(w, w, m, dtype=torch.cfloat))
    def forward(s, x):
        B, w, L = x.shape
        xf = torch.fft.rfft(x, dim=-1); m = min(s.m, xf.shape[-1])
        out = torch.zeros(B, w, xf.shape[-1], dtype=torch.cfloat, device=x.device)
        out[:, :, :m] = torch.einsum("bil,iol->bol", xf[:, :, :m], s.wt[:, :, :m])
        return torch.fft.irfft(out, n=L, dim=-1)

class FNO(nn.Module):
    def __init__(s, cin, w=32, m=12, layers=4, pad=0.1, p=0.0, out=4):
        super().__init__()
        s.lift = nn.Linear(cin, w); s.pad = pad; s.drop = nn.Dropout(p)
        s.spec = nn.ModuleList([SpecConv(w, m) for _ in range(layers)])
        s.skip = nn.ModuleList([nn.Conv1d(w, w, 1) for _ in range(layers)])
        s.proj = nn.Sequential(nn.Linear(w, 128), nn.GELU(), nn.Linear(128, out))
    def forward(s, x):                       # x (B,L,cin)
        h = s.lift(x).transpose(1, 2)
        P = int(round(s.pad * h.shape[-1]))
        if P: h = F.pad(h, (0, P))
        for sp, sk in zip(s.spec, s.skip): h = s.drop(F.gelu(sp(h) + sk(h)))
        if P: h = h[..., :-P]
        return s.proj(h.transpose(1, 2))

class DeepONet(nn.Module):
    def __init__(s, cin, K=128, width=256, depth=3, nf=6, out=4):
        super().__init__(); s.K, s.out, s.nf = K, out, nf
        def mlp(i, o):
            L, d = [], i
            for _ in range(depth): L += [nn.Linear(d, width), nn.GELU()]; d = width
            return nn.Sequential(*L, nn.Linear(d, o))
        s.branch = mlp(cin - 1, out * K); s.trunk = mlp(1 + 2 * nf, K); s.b = nn.Parameter(torch.zeros(out))
    def forward(s, x):                       # x (B,L,cin): last channel = tau/10
        c, t = x[:, 0, :-1], x[0, :, -1:]
        f = [t] + [fn(2 ** j * math.pi * t) for j in range(s.nf) for fn in (torch.sin, torch.cos)]
        T = s.trunk(torch.cat(f, -1))                         # (L,K)
        Bc = s.branch(c).view(-1, s.out, s.K)                 # (B,out,K)
        return torch.einsum("bok,lk->blo", Bc, T) + s.b

def n_params(m): return sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters())

def build(kind, cin, seed, **kw):
    set_seed(seed)
    return (FNO(cin, **kw) if kind == "fno" else DeepONet(cin, **kw)).to(DEV)

# ---------- training / prediction ----------
def make_x(cond, tg):
    B, L = cond.shape[0], tg.shape[0]
    return torch.cat([cond[:, None, :].expand(B, L, -1), (tg / 10.0)[None, :, None].expand(B, L, 1)], -1)

def fit(model, cond, Y, tgrid, label_len, epochs, seed, bs=64, lr=2e-3, wd=1e-4):
    c = torch.tensor(cond, device=DEV); Yt = torch.tensor(Y[:, :label_len], dtype=torch.float32, device=DEV)
    tg = torch.tensor(tgrid, dtype=torch.float32, device=DEV); n = c.shape[0]; steps = math.ceil(n / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    g = torch.Generator().manual_seed(seed); hist = []
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(DEV); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.mse_loss(model(make_x(c[idx], tg))[:, :label_len], Yt[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item() * len(idx)
        hist.append(tot / n)
        if LOG_EVERY and (ep + 1) % LOG_EVERY == 0: print(f'    epoch {ep+1}/{epochs}  loss {hist[-1]:.3e}  {time.time()-t0:.0f}s', flush=True)
    if DEV.type == "cuda": torch.cuda.synchronize()
    return dict(hist=hist, seconds=time.time() - t0,
                peak_mb=torch.cuda.max_memory_allocated() / 1e6 if DEV.type == "cuda" else 0.0)

@torch.no_grad()
def predict(model, cond, tgrid, bs=256):
    model.eval(); tg = torch.tensor(tgrid, dtype=torch.float32, device=DEV); c = torch.tensor(cond, device=DEV)
    return torch.cat([model(make_x(c[i:i + bs], tg)).float().cpu() for i in range(0, len(c), bs)]).numpy()

def pooled_rel(pred, y):                     # Amendment 3 A1; NaN if RMS(y) < 1e-8
    d = np.sqrt(((pred - y) ** 2).sum((0, 1))); r = np.sqrt((y ** 2).sum((0, 1)))
    rms = np.sqrt((y ** 2).mean((0, 1)))
    return np.where(rms < 1e-8, np.nan, d / np.maximum(r, 1e-300))

# ---- Phase 3 additions: initial-state encoding (x6 = loader features, motif = 39 size-agnostic motif features) ----
def motif_features(th, ph, N):
    b = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    out = np.zeros((len(N), 3 + 9 + 27))
    for i, L in enumerate(N):
        B = b[i, :L]
        out[i, :3] = B.mean(0)
        out[i, 3:12] = np.einsum("ia,ib->ab", B[:-1], B[1:]).ravel() / (L - 1)
        out[i, 12:] = np.einsum("ia,ib,ic->abc", B[:-2], B[1:-1], B[2:]).ravel() / (L - 2)
    return out

_adapt_base = adapt
def adapt(ts, verbose=False):
    d = _adapt_base(ts, verbose); a = _arrays(ts)
    d["th"] = a["theta"].astype(np.float64); d["ph"] = a["phi"].astype(np.float64)
    d["kind"] = a["kind"].astype(str) if "kind" in a else np.array([""] * len(d["N"]))
    return d

def take(d, idx):
    return {k: (v if k == "times" else v[idx]) for k, v in d.items()}

def cond_raw(d, use_N, enc="x6"):
    init = d["inf"] if enc == "x6" else motif_features(d["th"], d["ph"], d["N"])
    return np.concatenate([d["pf"], init] + ([(d["N"] / 18.0)[:, None]] if use_N else []), 1)

def make_stats(tr, use_N, enc="x6"):
    c = cond_raw(tr, use_N, enc)
    scale = np.maximum(np.sqrt((tr["Y"][:, :101] ** 2).mean((0, 1))), 1e-3)
    return dict(mu=c.mean(0), sd=c.std(0) + 1e-6, scale=scale, use_N=use_N, enc=enc)

def cond_std(d, st):
    return ((cond_raw(d, st["use_N"], st["enc"]) - st["mu"]) / st["sd"]).astype(np.float32)

# ---- 3.1b: chain-encoder variant ----
def chain_block(d):
    th, ph, N = d["th"], d["ph"], d["N"]; n = len(N)
    b = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    m = (np.arange(18)[None, :] < N[:, None]).astype(np.float64)
    return np.concatenate([b * m[..., None], m[..., None]], -1).reshape(n, -1)       # (n,72)

_cond_raw_prev = cond_raw
def cond_raw(d, use_N, enc="x6"):
    if enc != "chain": return _cond_raw_prev(d, use_N, enc)
    return np.concatenate([d["pf"], (d["N"] / 18.0)[:, None], chain_block(d)], 1)

def make_stats(tr, use_N, enc="x6"):
    c = cond_raw(tr, use_N, enc); mu, sd = c.mean(0), c.std(0) + 1e-6
    if enc == "chain": mu[3:] = 0.0; sd[3:] = 1.0
    scale = np.maximum(np.sqrt((tr["Y"][:, :101] ** 2).mean((0, 1))), 1e-3)
    return dict(mu=mu, sd=sd, scale=scale, use_N=use_N, enc=enc)

class ChainFNO(nn.Module):
    def __init__(s, cin=None, w=32, m=12, layers=4, pad=0.1, p=0.0, ch=32):
        super().__init__()
        s.enc = nn.Sequential(nn.Conv1d(4, ch, 3, padding=1), nn.GELU(), nn.Conv1d(ch, ch, 3, padding=2, dilation=2), nn.GELU(),
                              nn.Conv1d(ch, ch, 3, padding=4, dilation=4), nn.GELU(), nn.Conv1d(ch, ch, 3, padding=8, dilation=8), nn.GELU())
        s.fno = FNO(3 + 2 * ch + 1, w, m, layers, pad, p)
    def forward(s, x):
        c = x[:, 0, :-1]; B, L, _ = x.shape
        base = c[:, :3]; chn = c[:, 3:].reshape(B, 18, 4); mask = chn[..., 3:4]
        h = s.enc(chn.transpose(1, 2)).transpose(1, 2)
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1); mx = (h - 1e4 * (1 - mask)).max(1).values
        z = torch.cat([base, mean, mx], -1)
        return s.fno(torch.cat([z[:, None, :].expand(B, L, -1), x[:, :, -1:]], -1))

LOG_EVERY = int(os.environ.get("LOG_EVERY", "0"))
