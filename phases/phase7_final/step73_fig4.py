"""Fig. 4 restyled; drawn from results/phase6/tables only; data asserted equal to the locked Phase 6 figure data."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style
style.apply()
TB = "results/phase6/tables/"
cfg = json.load(open("configs/phase6.json")); VIEWS = cfg["eval_views"]; A1 = cfg["alphas"]["primary"]; assert len(VIEWS) == 7
COL = {"spread": "#257de0", "drift": "#f47230", "halfwidth": "#00b894", "fixed_horizon": "#7f7f7f"}
MK = {"spread": "o", "drift": "s", "halfwidth": "^", "fixed_horizon": "x"}
LAB = {"spread": "ensemble spread", "drift": "energy drift", "halfwidth": "Mondrian half-width (time only)", "fixed_horizon": "fixed horizon (exploratory)"}
OFF = {"spread": -0.24, "drift": -0.08, "halfwidth": 0.08, "fixed_horizon": 0.24}
SG4 = ["spread", "drift", "halfwidth", "fixed_horizon"]; FAMS = ["lfim", "xxz"]; NAME = {"lfim": "LFIM (m_z)", "xxz": "XXZ (c_zz)"}
UNITS = ["ID", "S1", "S2", "S3", "S4"]; UV = {"ID": ["test_id"], "S1": ["S1"], "S2": ["S2", "S2N18"], "S3": ["S3"], "S4": ["S4a", "S4b"]}
rr = pd.read_csv(TB + "realized_risk_shift.csv"); au = pd.read_csv(TB + "auroc.csv"); sm = pd.read_csv(TB + "crc_summary.csv")
def check_risk(fam, unit, sg, a, val):
    z = np.load(TB + f"crc_{fam}.npz")
    L = np.concatenate([z[f"{sg}__a{a}__{v}__loss"][:10].mean(0) for v in UV[unit]])
    assert np.isclose(L.mean(), val, atol=1e-12), (fam, unit, sg, a)
a = A1; fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.7)); data = []
for ri, fam in enumerate(FAMS):
    ax = axs[ri, 0]
    for sg in SG4:
        d = rr[(rr.family == fam) & (rr.alpha == a) & (rr.signal == sg) & (rr.kind.isin(["ID", "axis"]))].set_index("unit").loc[UNITS]
        for u in UNITS: check_risk(fam, u, sg, a, d.loc[u, "risk"])
        x = np.arange(5) + OFF[sg]
        ax.errorbar(x, d.risk, yerr=[d.risk - d.ci_lo, d.ci_hi - d.risk], fmt=MK[sg], color=COL[sg], ms=3.5, elinewidth=0.7, capsize=1.5, lw=0)
        data += [dict(panel="a", family=fam, alpha=a, x=u, signal=sg, value=d.loc[u, "risk"], lo=d.loc[u, "ci_lo"], hi=d.loc[u, "ci_hi"]) for u in UNITS]
    ax.axhline(a, color="#555", ls="--", lw=0.7); ax.text(4.45, a + 0.03, f"alpha = {a}", ha="right", color="#555", fontsize=6.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(UNITS); ax.set_ylim(0, 1.02); ax.set_ylabel(f"{NAME[fam]}\nrealized risk")
    ax = axs[ri, 1]
    for sg in SG4:
        d = sm[(sm.family == fam) & (sm.alpha == a) & (sm.signal == sg)].set_index("view").loc[VIEWS]
        ax.plot(np.arange(7) + OFF[sg] * 0.8, d.at_or_before, MK[sg], color=COL[sg], ms=3.5, lw=0)
        data += [dict(panel="b", family=fam, alpha=a, x=v, signal=sg, value=d.loc[v, "at_or_before"], lo=np.nan, hi=np.nan) for v in VIEWS]
    ax.set_xticks(range(7)); ax.set_xticklabels(VIEWS, rotation=40, ha="right"); ax.set_ylim(0, 1.05); ax.set_ylabel("stop at or before\noracle horizon")
    ax = axs[ri, 2]
    for sg in SG4[:3]:
        d = au[(au.family == fam) & (au.signal == sg)].set_index("view").loc[VIEWS]
        ax.errorbar(np.arange(7) + OFF[sg] * 1.3, d.auroc, yerr=[d.auroc - d.ci_lo, d.ci_hi - d.auroc], fmt=MK[sg], color=COL[sg], ms=3.5, elinewidth=0.7, capsize=1.5, lw=0)
        data += [dict(panel="c", family=fam, alpha=np.nan, x=v, signal=sg, value=d.loc[v, "auroc"], lo=d.loc[v, "ci_lo"], hi=d.loc[v, "ci_hi"]) for v in VIEWS]
    ax.axhline(0.5, color="#555", ls="--", lw=0.7); ax.set_xticks(range(7)); ax.set_xticklabels(VIEWS, rotation=40, ha="right"); ax.set_ylim(0.35, 1.0); ax.set_ylabel("AUROC (pointwise)")
axs[0, 0].set_title(f"(a) realized risk, alpha = {a}", loc="left"); axs[0, 1].set_title("(b) stop at or before oracle", loc="left"); axs[0, 2].set_title("(c) AUROC, error > epsilon", loc="left")
fig.legend(handles=[Line2D([0], [0], marker=MK[s], color=COL[s], ls="", ms=4, label=LAB[s]) for s in SG4], loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1)); style.save(fig, "fig4_risk_horizon_auroc")
new = pd.DataFrame(data); new.to_csv("paper/figures/fig4_risk_horizon_auroc_data.csv", index=False)
old = pd.read_csv("results/phase6/figures/fig4_risk_horizon_auroc_data.csv")
pd.testing.assert_frame_equal(new.reset_index(drop=True), old.reset_index(drop=True), check_exact=False, atol=1e-12, rtol=0)
print(f"fig4 written; plotted data equal to the locked Phase 6 figure data ({len(new)} rows)")
