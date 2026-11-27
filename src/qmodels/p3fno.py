import math, os, time
import numpy as np, torch, torch.nn as nn
from qmodels.p3common import *
from qmodels.p3baselines import MODEL_ID, sha

QLEV = (0.025, 0.05, 0.5, 0.95, 0.975); NQ = len(QLEV)

def _swap_head(base, nout):
    hit = None
    for name, mod in base.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == 4: hit = (name, mod)
        elif isinstance(mod, nn.Conv1d) and mod.out_channels == 4 and mod.kernel_size == (1,): hit = (name, mod)
    assert hit is not None, "no 4-output head found in ChainFNO"
    name, mod = hit; parts = name.split("."); parent = base
    for q in parts[:-1]: parent = getattr(parent, q)
    new = nn.Linear(mod.in_features, nout) if isinstance(mod, nn.Linear) else nn.Conv1d(mod.in_channels, nout, 1)
    setattr(parent, parts[-1], new.to(DEV)); return name

class QFNO(nn.Module):
    """ChainFNO with the last 4-output layer widened to 5 quantile levels x 4 observables."""
    def __init__(s, cin, w, m):
        super().__init__(); s.base = ChainFNO(cin, w=w, m=m); s.head = _swap_head(s.base, 4 * NQ)
    def forward(s, x):
        o = s.base(x)
        if o.shape[-1] != 4 * NQ and o.shape[1] == 4 * NQ: o = o.transpose(1, 2)
        return o.reshape(o.shape[0], o.shape[1], NQ, 4)

def _x(cond, tg):
    c = torch.as_tensor(np.asarray(cond), dtype=torch.float32, device=DEV); t = torch.as_tensor(np.asarray(tg), dtype=torch.float32, device=DEV)
    return make_x(c, t).float()

def fit2(model, cond, Y, tg, L, epochs, seed, bs=64, lr=2e-3, wd=1e-4):
    """Same optimiser, schedule and clipping as p3common.fit, with pinball loss for the quantile heads."""
    set_seed(seed); g = torch.Generator().manual_seed(seed)
    x = _x(cond, tg); Yt = torch.as_tensor(Y, dtype=torch.float32).to(DEV)
    n = x.shape[0]; nb = math.ceil(n / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nb)
    tau = torch.tensor(QLEV, dtype=torch.float32, device=DEV)[None, None, :, None]
    every = int(os.environ.get("LOG_EVERY", "0")); hist = []; t0 = time.time()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(DEV); tot = 0.0
        for i in range(nb):
            idx = perm[i * bs:(i + 1) * bs]; out = model(x[idx])[:, :L]
            d = Yt[idx][:, :L, None, :] - out
            loss = torch.maximum(tau * d, (tau - 1) * d).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tot += float(loss) * len(idx)
        hist.append(tot / n)
        if every and (ep + 1) % every == 0: print(f"    epoch {ep+1}/{epochs}  loss {hist[-1]:.3e}  {time.time()-t0:.0f}s", flush=True)
    return dict(seconds=time.time() - t0, peak_mb=(torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0), hist=hist)

@torch.no_grad()
def fwd(model, cond, tg, mc=False, bs=256):
    model.eval()
    if mc:
        dos = [q for q in model.modules() if isinstance(q, nn.Dropout)]
        if dos:
            for q in dos: q.train()
        else: model.train()
    x = _x(cond, tg)
    return np.concatenate([model(x[i:i + bs].to(DEV)).float().cpu().numpy() for i in range(0, len(x), bs)])

def train_variant(fam, variant, w, m, p, epochs, seed_idx, tr, va, st, n_mc=30):
    X = cond_std(tr, st); Y = (tr["Y"][:, :101] / st["scale"]).astype(np.float32); tg = tr["times"][:101]
    seed = seed_for(fam, MODEL_ID[variant], seed_idx); set_seed(seed); cin = X.shape[1] + 1
    if variant == "fno_q": model = QFNO(cin, w, m).to(DEV)
    else: model = ChainFNO(cin, w=w, m=m, p=(p if variant == "fno_d" else 0.0)).to(DEV)
    r = fit2(model, X, Y, tg, 101, epochs, seed) if variant == "fno_q" else fit(model, X, Y, tg, 101, epochs, seed)
    Xv = cond_std(va, st); Yv = va["Y"][:, :101]; sc = st["scale"]; extra = {}
    if variant == "fno_p": P = fwd(model, Xv, tg)
    elif variant == "fno_d":
        det = fwd(model, Xv, tg); torch.manual_seed(seed + 777)
        P = np.mean([fwd(model, Xv, tg, mc=True) for _ in range(n_mc)], 0)
        extra["val_det"] = float(np.nanmean(pooled_rel(det * sc, Yv)))
    else:
        Q = fwd(model, Xv, tg); P = Q[:, :, 2]; Ys = (Yv / sc)[:, :, None, :] if np.ndim(sc) else Yv[:, :, None, :]
        cov = ((Yv / sc >= Q[:, :, 1]) & (Yv / sc <= Q[:, :, 3])).mean((0, 1))
        for j, o in enumerate(OBS): extra[f"cov90_{o}"] = float(cov[j])
    assert np.isfinite(P).all(), "non-finite predictions"
    e = pooled_rel(P * sc, Yv)
    return model, dict(val_mean=float(np.nanmean(e)), val_obs=[float(v) for v in e], params=n_params(model), minutes=r["seconds"] / 60,
                       peak_mb=r["peak_mb"], final_loss=float(r["hist"][-1]), hist=np.array(r["hist"], dtype=np.float32), extra=extra)
