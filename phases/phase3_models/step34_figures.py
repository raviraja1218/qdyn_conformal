import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
T = "results/phase3/tables/"; D = "data/predictions"; O = "results/phase3/figures/"; os.makedirs(O, exist_ok=True)
FAMS = ("tfim", "lfim", "xxz"); HZ = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}; OBS = ("m_z", "m_x", "c_zz", "e"); G = np.linspace(0, 10, 201)
INK, SUB, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = {"fno_p": "#257de0", "don": "#f47230", "gp": "#00b894", "fno_d": "#f47230", "fno_q": "#00b894"}
NAME = {"fno_p": "FNO-P", "fno_d": "FNO-D", "fno_q": "FNO-Q", "don": "DeepONet", "gp": "GP"}; MK = {"fno_p": "o", "don": "s", "gp": "^"}; LS = {"fno_p": "-", "don": "--", "gp": ":"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": SUB,
    "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "figure.facecolor": "white"})
def save(fig, name): fig.savefig(O + name + ".png"); fig.savefig(O + name + ".pdf"); plt.close(fig); print("wrote", name, flush=True)
def lab(f, s): z = np.load(f"{D}/{f}/labels_{s}.npz"); return {k: z[k] for k in z.files}
def pt(v, z):
    if v == "fno_p": return np.concatenate([z["pred_win"], z["pred"][:, 101:]], 1).astype(np.float64)
    return (z["pred"] if v == "don" else z["mean"]).astype(np.float64)
def endlabels(a, items, dx=6):
    items = sorted(items, key=lambda t: t[1])
    for r, (x, y, text) in enumerate(items): a.annotate(text, (x, y), xytext=(dx, 7 * (r - (len(items) - 1) / 2)), textcoords="offset points", color=SUB, fontsize=8, va="center")
A = pd.read_csv(T + "accuracy_shift_axes.csv"); S = pd.read_csv(T + "accuracy_by_set.csv"); B = pd.read_csv(T + "accuracy_bar_decision.csv")

# 1 learning curves
fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.4), sharex=True)
for j, f in enumerate(FAMS):
    for i, vs in enumerate((("fno_p", "fno_d"), ("fno_q",))):
        a = ax[i, j]; its = []
        for v in vs:
            H = np.array([np.load(f"{D}/checkpoints/{f}/{v}/hist{k}.npy") for k in range(10)]); x = np.arange(1, H.shape[1] + 1)
            a.fill_between(x, H.min(0), H.max(0), color=C[v], alpha=0.18, lw=0); a.plot(x, H.mean(0), color=C[v], lw=1.5, label=NAME[v]); its.append((x[-1], H.mean(0)[-1], NAME[v]))
        a.set_yscale("log"); a.set_xlim(right=H.shape[1] * 1.2); endlabels(a, its)
        if i == 0: a.set_title(f.upper())
        if j == 0: a.set_ylabel("training MSE, scaled targets" if i == 0 else "training pinball loss, scaled targets")
        if i == 1: a.set_xlabel("epoch")
        a.legend(loc="upper right")
fig.suptitle("Training loss, mean over 10 seeds (band = min to max)", y=1.0, fontsize=10, color=INK); fig.tight_layout(); save(fig, "fig_learning_curves")

# 2 predicted vs exact
fig, ax = plt.subplots(3, 2, figsize=(10, 8.2), sharex=True)
for r, f in enumerate(FAMS):
    L = lab(f, "test"); y = L["obs"][..., OBS.index(HZ[f])]; j = OBS.index(HZ[f])
    P = {v: np.mean([pt(v, np.load(f"{D}/{f}/{v}/seed{k}_test.npz"))[..., j] for k in range(10)], 0) for v in ("fno_p", "don")}
    rms = np.sqrt((y[:, :101] ** 2).mean()); e = np.sqrt(((P["fno_p"][:, :101] - y[:, :101]) ** 2).mean(1)) / rms; order = np.argsort(e)
    for c, (nm, i) in enumerate((("median-error case", order[len(order) // 2]), ("worst case", order[-1]))):
        a = ax[r, c]; a.plot(G, y[i], color=INK, lw=1.5, label="exact"); a.plot(G, P["fno_p"][i], color=C["fno_p"], lw=1.5, label="FNO-P (10-seed mean)")
        a.plot(G, P["don"][i], color=C["don"], lw=1.5, ls="--", label="DeepONet (10-seed mean)"); a.axvline(5, color=AXIS, ls=":", lw=1.2)
        a.set_title(f"{f.upper()}  {HZ[f]}  {nm}  (N={int(L['N'][i])}, {L['kind'][i]})", fontsize=9)
        if c == 0: a.set_ylabel(HZ[f])
        if r == 2: a.set_xlabel("time tau")
        if r == 0 and c == 0: a.legend(loc="lower left", fontsize=8); a.text(5.15, a.get_ylim()[1], "training window ends", color=SUB, fontsize=8, va="top")
fig.tight_layout(); save(fig, "fig_predicted_vs_exact")

# 3 error vs time
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for j, f in enumerate(FAMS):
    a = ax[j]; d = A[(A.axis == "time") & (A.family == f) & (A.set == "test") & (A.observable == HZ[f])]; its = []
    for v in ("fno_p", "don", "gp"):
        r = d[d.variant == v].sort_values("tau"); a.plot(r.tau, r.err_mean, color=C[v], lw=1.5, ls=LS[v], marker=MK[v], ms=5.5, markevery=2, label=NAME[v]); its.append((r.tau.iloc[-1], r.err_mean.iloc[-1], NAME[v]))
    a.set_yscale("log"); a.axvline(5, color=AXIS, ls=":", lw=1.2); a.set_xlim(0, 11.8); endlabels(a, its); a.set_title(f"{f.upper()}  {HZ[f]}"); a.set_xlabel("time tau")
    if j == 0: a.set_ylabel("relative error on test"); a.legend(loc="lower right", fontsize=8); a.text(5.15, a.get_ylim()[0] * 1.4, "training window ends", color=SUB, fontsize=8)
fig.tight_layout(); save(fig, "fig_error_vs_time")

# 4 error vs N
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for j, f in enumerate(FAMS):
    a = ax[j]; o = HZ[f]
    d = pd.concat([A[(A.axis == "N") & (A.family == f) & (A.window == "<=5") & (A.observable == o)], S[(S.family == f) & (S.window == "<=5") & (S.observable == o) & (S.set.isin(["S2_N14", "S2_N16", "S2_N18"]))]])
    d = d.assign(N=d["set"].str.extract(r"N(\d+)$")[0].astype(int)); idmax = d[d["set"].str.startswith("testN")].N.max()
    for v in ("fno_p", "don", "gp"):
        r = d[d.variant == v].sort_values("N"); a.plot(r.N, r.err_mean, color=C[v], lw=1.5, ls=LS[v], marker=MK[v], ms=5.5, label=NAME[v])
        sh = r[r.N > idmax]; a.scatter(sh.N, sh.err_mean, s=34, facecolors="white", edgecolors=C[v], zorder=3, linewidths=1.5, marker=MK[v])
    a.axvline((idmax + 14) / 2, color=AXIS, ls=":", lw=1.2); a.set_yscale("log"); a.set_title(f"{f.upper()}  {o}"); a.set_xlabel("chain length N (open markers: unseen sizes)")
    if j == 0: a.set_ylabel("relative error, tau <= 5"); a.legend(loc="upper left", fontsize=8)
fig.tight_layout(); save(fig, "fig_error_vs_N")

# 5 error vs S3 margin
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for j, f in enumerate(FAMS):
    a = ax[j]; o = HZ[f]; d = A[(A.axis == "S3_margin") & (A.family == f) & (A.window == "<=5") & (A.observable == o)].copy()
    m = d.desc.str.extract(r"margin ([\d.]+) to ([\d.]+)").astype(float); d["mid"] = (m[0] + m[1]) / 2
    for v in ("fno_p", "don", "gp"):
        r = d[d.variant == v].sort_values("mid"); a.plot(r.mid, r.err_mean, color=C[v], lw=1.5, ls=LS[v], marker=MK[v], ms=5.5, label=NAME[v])
    ref = S[(S.family == f) & (S.variant == "fno_p") & (S.set == "test") & (S.window == "<=5") & (S.observable == o)].err_mean.iloc[0]
    a.axhline(ref, color=C["fno_p"], lw=1, ls=(0, (1, 2)), alpha=0.7); a.text(0.98, ref, "FNO-P on ID test", transform=a.get_yaxis_transform(), ha="right", va="bottom", color=SUB, fontsize=8)
    if (d.mid > 0).all(): a.set_xscale("log")
    a.set_yscale("log"); a.set_title(f"{f.upper()}  {o}"); a.set_xlabel("distance outside the observed training range (parameter units)")
    if j == 0: a.set_ylabel("relative error on S3, tau <= 5"); a.legend(loc="upper left", fontsize=8)
fig.tight_layout(); save(fig, "fig_error_vs_S3_margin")

# 6 bar decision
Bn = B.assign(pair=B.family.str.upper() + "  " + B.observable).iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.6, 4.9))
for yi, r in Bn.iterrows():
    if r.trivial: ax.plot(r.fno_p_mean, yi, "o", mfc="white", mec=SUB, ms=7, mew=1.5); tx = "trivial pair (persistence error < 5%)"
    else:
        col = C["fno_p"] if r.below_5pct else C["don"]; ax.hlines(yi, r.ci95_lo, r.ci95_hi, color=col, lw=1.5); ax.plot(r.fno_p_mean, yi, "o", color=col, ms=7); ax.plot(r.fno_p_worst, yi, "|", color=col, ms=10, mew=1.5)
        tx = "meets bar" if r.below_5pct else "misses bar"
    ax.text(1.02, yi, f"{100 * r.fno_p_mean:.1f}%  {tx}", transform=ax.get_yaxis_transform(), va="center", color=SUB, fontsize=8.5)
ax.axvline(0.05, color=INK, ls="--", lw=1); ax.set_xscale("log"); ax.set_yticks(range(len(Bn))); ax.set_yticklabels(Bn.pair); ax.set_xlabel("FNO-P pooled relative error on test, tau <= 5"); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], color=C["fno_p"], marker="o", lw=1.5, label="meets 5% bar"), Line2D([], [], color=C["don"], marker="o", lw=1.5, label="misses 5% bar"), Line2D([], [], color=SUB, marker="o", mfc="white", lw=0, label="trivial pair")],
          loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
ax.set_title("Accuracy bar: mean over 10 seeds; line = 95% cell-bootstrap interval; tick = worst seed", fontsize=9)
fig.tight_layout(); save(fig, "fig_bar_decision")
print("FIGURES DONE")
