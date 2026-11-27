import math, hashlib, itertools
import numpy as np, torch, torch.nn as nn
from qmodels.p3common import *

MODEL_ID = {"fno_p": 0, "gp": 1, "don": 2, "fno_d": 3, "fno_q": 4}
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# ---------------- DeepONet with chain encoder ----------------
def _enc(ch=32):
    return nn.Sequential(nn.Conv1d(4, ch, 3, padding=1), nn.GELU(), nn.Conv1d(ch, ch, 3, padding=2, dilation=2), nn.GELU(),
                         nn.Conv1d(ch, ch, 3, padding=4, dilation=4), nn.GELU(), nn.Conv1d(ch, ch, 3, padding=8, dilation=8), nn.GELU())
class ChainDeepONet(nn.Module):
    def __init__(s, cin=None, K=64, width=128, depth=3, ch=32):
        super().__init__(); s.enc = _enc(ch); s.don = DeepONet(3 + 2 * ch + 1, K=K, width=width, depth=depth)
    def forward(s, x):
        c = x[:, 0, :-1]; B, L, _ = x.shape
        base = c[:, :3]; chn = c[:, 3:].reshape(B, 18, 4); mask = chn[..., 3:4]
        h = s.enc(chn.transpose(1, 2)).transpose(1, 2)
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1); mx = (h - 1e4 * (1 - mask)).max(1).values
        z = torch.cat([base, mean, mx], -1)
        return s.don(torch.cat([z[:, None, :].expand(B, L, -1), x[:, :, -1:]], -1))

def make_model(kind, cin, cfg):
    if kind == "fno_p": return ChainFNO(cin, w=cfg["w"], m=cfg["m"]).to(DEV)
    if kind == "don": return ChainDeepONet(cin, K=cfg["K"], width=cfg["width"], depth=cfg["depth"]).to(DEV)
    raise ValueError(kind)

def train_eval(fam, kind, cfg, epochs, seed_idx, tr, va, st):
    X = cond_std(tr, st); Y = (tr["Y"][:, :101] / st["scale"]).astype(np.float32); tg = tr["times"][:101]
    seed = seed_for(fam, MODEL_ID[kind], seed_idx); set_seed(seed); m = make_model(kind, X.shape[1] + 1, cfg)
    r = fit(m, X, Y, tg, 101, epochs, seed)
    p = predict(m, cond_std(va, st), tg) * st["scale"]; assert np.isfinite(p).all(), "non-finite predictions"
    e = pooled_rel(p, va["Y"][:, :101])
    return m, dict(val_mean=float(np.nanmean(e)), val_obs=[float(v) for v in e], params=n_params(m),
                   minutes=r["seconds"] / 60, peak_mb=r["peak_mb"], final_loss=float(r["hist"][-1]))

# ---------------- exact GP ----------------
def kern(A, B, ls, sf2, kind):                         # autograd-safe (used for ML-II on small n)
    As, Bs = A / ls, B / ls
    d2 = ((As * As).sum(1)[:, None] + (Bs * Bs).sum(1)[None, :] - 2.0 * (As @ Bs.T)).clamp_min(0.0)
    if kind == "rbf": return sf2 * torch.exp(-0.5 * d2)
    r = torch.sqrt(d2 + 1e-12) * math.sqrt(5.0)
    return sf2 * (1 + r + r * r / 3.0) * torch.exp(-r)

@torch.no_grad()
def kern_big(A, B, ls, sf2, kind):                     # in-place, low memory
    As, Bs = A / ls, B / ls
    d = As @ Bs.T; d.mul_(-2.0); d.add_((As * As).sum(1)[:, None]); d.add_((Bs * Bs).sum(1)[None, :]); d.clamp_(min=0.0)
    if kind == "rbf": return d.mul_(-0.5).exp_().mul_(sf2)
    r = d.add_(1e-12).sqrt_().mul_(math.sqrt(5.0)); e = torch.exp(-r)
    q = r * r; q.div_(3.0); r.add_(q); del q
    r.add_(1.0).mul_(e).mul_(sf2); return r

def _chol(K):
    try: return torch.linalg.cholesky(K)
    except RuntimeError:
        K.diagonal().add_(1e-4); return torch.linalg.cholesky(K)

def gp_mll_fit(X, y, kind, steps=150, lr=0.05):
    D = X.shape[1]; kw = dict(dtype=torch.float64, device=DEV)
    ll = torch.full((D,), math.log(3.0), requires_grad=True, **kw); lsf = torch.tensor(0.0, requires_grad=True, **kw); lsn = torch.tensor(math.log(1e-2), requires_grad=True, **kw)
    opt = torch.optim.Adam([ll, lsf, lsn], lr=lr); n = X.shape[0]; I = torch.eye(n, **kw)
    for _ in range(steps):
        K = kern(X, X, ll.exp(), lsf.exp(), kind) + (lsn.exp() + 1e-6) * I
        L = torch.linalg.cholesky(K); a = torch.cholesky_solve(y[:, None], L)
        nll = 0.5 * (y[:, None] * a).sum() + torch.log(torch.diagonal(L)).sum()
        opt.zero_grad(); nll.backward(); opt.step()
        with torch.no_grad(): lsn.clamp_(min=math.log(1e-5))
    return dict(ls=ll.exp().detach(), sf2=float(lsf.exp()), sn2=float(lsn.exp()), nll=float(nll) / n)

def gp_inputs(d, st):
    n, T = d["Y"].shape[0], 101
    c = torch.tensor(cond_std(d, st), dtype=torch.float64, device=DEV)
    tau = torch.tensor((d["times"][:T] - 2.5) / 1.5, dtype=torch.float64, device=DEV)
    return torch.cat([c[:, None, :].expand(n, T, -1), tau[None, :, None].expand(n, T, 1)], -1).reshape(n * T, -1)

def gp_targets(d, st):
    return torch.tensor((d["Y"][:, :101] / st["scale"]).reshape(-1, 4), dtype=torch.float64, device=DEV)

def gp_run(Xall, Yall, Xva, Yva, st, hyps, kind, M, rng_seed, n_va, T=101):
    rng = np.random.default_rng(rng_seed); idx = rng.choice(Xall.shape[0], M, replace=False)
    it = torch.tensor(idx, device=DEV); Xs, ys = Xall[it], Yall[it]; mu = ys.mean(0); preds = []
    for j in range(4):
        h = hyps[kind][j]; K = kern_big(Xs, Xs, h["ls"], h["sf2"], kind); K.diagonal().add_(h["sn2"] + 1e-6)
        L = _chol(K); del K
        alpha = torch.cholesky_solve((ys[:, j] - mu[j])[:, None], L); del L
        out = torch.cat([kern_big(Xva[i:i + 4096], Xs, h["ls"], h["sf2"], kind) @ alpha for i in range(0, Xva.shape[0], 4096)])
        preds.append(out[:, 0] + mu[j])
    P = torch.stack(preds, -1).reshape(n_va, T, 4).cpu().numpy() * st["scale"]; assert np.isfinite(P).all()
    return pooled_rel(P, Yva), idx, mu.cpu().numpy()
