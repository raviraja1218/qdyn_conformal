"""Step 6.5: Fig. 4 (alpha 0.10) and Fig. S3 (alpha 0.05), single-trajectory panel, supplement tables."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from horizons import p6data as P, signals as S, crc6 as C
from horizons.oracle import first_exceed_index

TB, FG = "results/phase6/tables/", "results/phase6/figures/"
cfg = json.load(open("configs/phase6.json")); VIEWS = cfg["eval_views"]
A1, A2 = cfg["alphas"]["primary"], cfg["alphas"]["secondary"]
COL = {"spread": "#257de0", "drift": "#f47230", "halfwidth": "#00b894", "fixed_horizon": "#7f7f7f"}
MK = {"spread": "o", "drift": "s", "halfwidth": "^", "fixed_horizon": "x"}
LAB = {"spread": "ensemble spread", "drift": "energy drift", "halfwidth": "Mondrian half-width (time only)", "fixed_horizon": "fixed horizon (exploratory)"}
OFF = {"spread": -0.24, "drift": -0.08, "halfwidth": 0.08, "fixed_horizon": 0.24}
SG4 = ["spread", "drift", "halfwidth", "fixed_horizon"]
FAMS = ["lfim", "xxz"]; NAME = {"lfim": "LFIM (m_z)", "xxz": "XXZ (c_zz)"}
UNITS = ["ID", "S1", "S2", "S3", "S4"]
UV = {"ID": ["test_id"], "S1": ["S1"], "S2": ["S2", "S2N18"], "S3": ["S3"], "S4": ["S4a", "S4b"]}
rr = pd.read_csv(TB + "realized_risk_shift.csv"); au = pd.read_csv(TB + "auroc.csv"); sm = pd.read_csv(TB + "crc_summary.csv")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})


def check_risk(fam, unit, sg, a, val):
    z = np.load(TB + f"crc_{fam}.npz")
    L = np.concatenate([z[f"{sg}__a{a}__{v}__loss"][:10].mean(0) for v in UV[unit]])
    assert np.isclose(L.mean(), val, atol=1e-12), (fam, unit, sg, a)


def fig4(a, name):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4)); data = []
    for ri, fam in enumerate(FAMS):
        ax = axs[ri, 0]
        for sg in SG4:
            d = rr[(rr.family == fam) & (rr.alpha == a) & (rr.signal == sg) & (rr.kind.isin(["ID", "axis"]))].set_index("unit").loc[UNITS]
            for u in UNITS: check_risk(fam, u, sg, a, d.loc[u, "risk"])
            x = np.arange(5) + OFF[sg]
            ax.errorbar(x, d.risk, yerr=[d.risk - d.ci_lo, d.ci_hi - d.risk], fmt=MK[sg], color=COL[sg], ms=5, elinewidth=1, capsize=2, lw=0)
            data += [dict(panel="a", family=fam, alpha=a, x=u, signal=sg, value=d.loc[u, "risk"], lo=d.loc[u, "ci_lo"], hi=d.loc[u, "ci_hi"]) for u in UNITS]
        ax.axhline(a, color="#555", ls="--", lw=0.9); ax.text(4.45, a + 0.02, f"α = {a}", ha="right", color="#555", fontsize=8)
        ax.set_xticks(range(5)); ax.set_xticklabels(UNITS); ax.set_ylim(0, 1.02); ax.set_ylabel(f"{NAME[fam]}\nrealized risk")
        ax = axs[ri, 1]
        for sg in SG4:
            d = sm[(sm.family == fam) & (sm.alpha == a) & (sm.signal == sg)].set_index("view").loc[VIEWS]
            ax.plot(np.arange(7) + OFF[sg] * 0.8, d.at_or_before, MK[sg], color=COL[sg], ms=5, lw=0)
            data += [dict(panel="b", family=fam, alpha=a, x=v, signal=sg, value=d.loc[v, "at_or_before"], lo=np.nan, hi=np.nan) for v in VIEWS]
        ax.set_xticks(range(7)); ax.set_xticklabels(VIEWS, rotation=30); ax.set_ylim(0, 1.05); ax.set_ylabel("certified stop at or before oracle")
        ax = axs[ri, 2]
        for sg in SG4[:3]:
            d = au[(au.family == fam) & (au.signal == sg)].set_index("view").loc[VIEWS]
            ax.errorbar(np.arange(7) + OFF[sg] * 1.3, d.auroc, yerr=[d.auroc - d.ci_lo, d.ci_hi - d.auroc], fmt=MK[sg], color=COL[sg], ms=5, elinewidth=1, capsize=2, lw=0)
            data += [dict(panel="c", family=fam, alpha=np.nan, x=v, signal=sg, value=d.loc[v, "auroc"], lo=d.loc[v, "ci_lo"], hi=d.loc[v, "ci_hi"]) for v in VIEWS]
        ax.axhline(0.5, color="#555", ls="--", lw=0.9); ax.set_xticks(range(7)); ax.set_xticklabels(VIEWS, rotation=30); ax.set_ylim(0.35, 1.0); ax.set_ylabel("AUROC (pointwise)")
    axs[0, 0].set_title(f"(a) realized risk, α = {a}", loc="left", fontsize=9)
    axs[0, 1].set_title("(b) certified stop ≤ oracle horizon", loc="left", fontsize=9)
    axs[0, 2].set_title("(c) AUROC for error > ε", loc="left", fontsize=9)
    hs = [Line2D([0], [0], marker=MK[s], color=COL[s], ls="", ms=6, label=LAB[s]) for s in SG4]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FG + name + ".png", dpi=200); fig.savefig(FG + name + ".pdf"); plt.close(fig)
    pd.DataFrame(data).to_csv(FG + name + "_data.csv", index=False)


def traj_panel():
    fam, view, r, sg, a = "lfim", "test_id", 0, "spread", A2
    j = P.OBS.index(cfg["horizon_observable"][fam]); eps = cfg["epsilon"]
    lam = float(np.load(TB + f"crc_{fam}.npz")[f"{sg}__a{a}__lam"][r]); assert np.isfinite(lam)
    s = np.load(TB + f"signals_{fam}_{view}.npz"); o = np.load(TB + f"oracle_{fam}_{view}.npz")
    d = P.load_p6(fam, "fno_p", r, view); err = np.abs(d["point"][..., j] - d["y"][..., j]); times = s["times"]; T = len(times)
    assert np.array_equal(first_exceed_index(err, eps), o["fail_idx"][r])
    cm = S.running_max(s["spread"]); ch = C.certified_horizon((cm < lam).sum(1), times, T); oh = o["oracle_h"][r]
    cand = np.where(~o["censored"][r] & (oh > 0))[0]; order = cand[np.argsort(oh[cand], kind="stable")]
    pick = [int(order[int(q * (len(order) - 1))]) for q in (0.1, 0.4, 0.7, 0.9)]
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4), sharex=True); rows = []
    for k, i in enumerate(pick):
        a0, a1 = axs[0, k], axs[1, k]
        a0.plot(times, err[i], color="#333", lw=1.2); a0.axhline(eps, color="#555", ls="--", lw=0.9)
        a1.plot(times, cm[i], color=COL["spread"], lw=1.4); a1.axhline(lam, color="#555", ls="--", lw=0.9)
        for ax in (a0, a1):
            ax.axvline(oh[i], color="#111", lw=1.1); ax.axvline(ch[i], color=COL["spread"], lw=1.1, ls=":")
        a0.set_title(f"trajectory {str(s['ids'][i])[:14]}", fontsize=8, loc="left"); a1.set_xlabel("time τ")
        rows.append(dict(id=str(s["ids"][i]), oracle_h=float(oh[i]), certified_h=float(ch[i]), lam=lam, alpha=a, seed=r, signal=sg))
    axs[0, 0].set_ylabel("|error| of m_z"); axs[1, 0].set_ylabel("spread (running max)")
    fig.legend(handles=[Line2D([0], [0], color="#111", lw=1.1, label="oracle horizon"), Line2D([0], [0], color=COL["spread"], lw=1.1, ls=":", label="certified stop"),
                        Line2D([0], [0], color="#555", ls="--", lw=0.9, label="ε (top) / λ̂ (bottom)")], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FG + "fig4b_trajectories.png", dpi=200); fig.savefig(FG + "fig4b_trajectories.pdf"); plt.close(fig)
    pd.DataFrame(rows).to_csv(FG + "fig4b_trajectories_data.csv", index=False)


fig4(A1, "fig4_risk_horizon_auroc"); fig4(A2, "figS3_risk_horizon_auroc_alpha005"); traj_panel()

# supplement tables
hs = sm[["family", "obs", "status", "signal", "prereg", "alpha", "view", "n_seeds", "risk_mean", "risk_min", "risk_max", "risk_old", "ratio", "ratio_unc",
         "at_or_before", "zero_oracle", "cert_mean", "lam_mean"]].copy()
hs.to_csv(TB + "horizon_summary_table.csv", index=False)
sens = hs.assign(old_minus_new=hs.risk_old - hs.risk_mean)[["family", "signal", "alpha", "view", "risk_mean", "risk_old", "old_minus_new"]]
sens.to_csv(TB + "sensitivity_old_convention.csv", index=False)
rows = []
for fam in cfg["families"]:
    z = np.load(TB + f"signals_{fam}_S1.npz")
    for nm, arr in (("spread", z["spread"][None]), ("drift", z["drift"][:10])):
        step = np.abs(np.diff(arr[..., 95:107], axis=-1)).reshape(-1, 11)
        at = np.median(step[:, 5]); nb = np.median(np.delete(step, 5, 1))
        rows.append(dict(family=fam, signal=nm, median_step_at_splice=float(at), median_step_neighbours=float(nb), ratio=float(at / nb)))
pd.DataFrame(rows).to_csv(TB + "signal_splice_jump.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(5).to_string(index=False))
print("\nold-convention risk gap (old - new), mean by alpha/signal (validated):")
print(sens[sens.family != "tfim"].groupby(["alpha", "signal"]).old_minus_new.agg(["mean", "min"]).round(4).to_string())
print("\nfiles:"); import os; print(sorted(f for f in os.listdir(FG)))
