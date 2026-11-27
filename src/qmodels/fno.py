"""Tiny conditional 1-D Fourier neural operator over time, plus a deep ensemble (rehearsal-grade)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, c_in, c_out, modes):
        super().__init__(); self.modes = modes
        self.w = nn.Parameter(torch.randn(c_in, c_out, modes, dtype=torch.cfloat) / (c_in * c_out))

    def forward(self, x):                                   # (B, C, T)
        xf = torch.fft.rfft(x, dim=-1); m = min(self.modes, xf.shape[-1])
        out = torch.zeros(x.shape[0], self.w.shape[1], xf.shape[-1], dtype=torch.cfloat, device=x.device)
        out[:, :, :m] = torch.einsum("bix,iox->box", xf[:, :, :m], self.w[:, :, :m])
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class FNO1d(nn.Module):
    def __init__(self, c_in, c_out=4, width=32, modes=12, layers=4):
        super().__init__()
        self.lift = nn.Linear(c_in, width)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, c_out))

    def forward(self, x):                                   # (B, T, C)
        h = self.lift(x).transpose(1, 2)
        for sp, pw in zip(self.spec, self.pw):
            h = F.gelu(sp(h) + pw(h))
        return self.proj(h.transpose(1, 2))


def build_inputs(x, times, mu, sd):
    """x (n, d) conditioning features -> (n, T, d+1): standardised features tiled over time plus tau/tau_max."""
    xn = (x - mu) / sd; n, T = len(xn), len(times)
    tt = np.broadcast_to((times / times.max())[None, :, None], (n, T, 1))
    return np.concatenate([np.repeat(xn[:, None, :], T, 1), tt], 2).astype(np.float32)


def fit_ensemble(X, Y, M=3, epochs=300, lr=3e-3, bs=64, width=32, modes=12, layers=4, seed0=0, device="cuda"):
    Xt, Yt = torch.tensor(X, device=device), torch.tensor(Y, device=device); n = len(Xt); models = []
    for m in range(M):
        torch.manual_seed(seed0 + m)
        net = FNO1d(X.shape[2], Y.shape[2], width, modes, layers).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for b in range(0, n, bs):
                ix = perm[b:b + bs]; loss = F.mse_loss(net(Xt[ix]), Yt[ix])
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        models.append(net.eval())
    return models


@torch.no_grad()
def predict_ensemble(models, X, device="cuda", bs=256):
    Xt = torch.tensor(X, device=device)
    return np.stack([torch.cat([net(Xt[i:i + bs]) for i in range(0, len(Xt), bs)]).cpu().numpy() for net in models])
