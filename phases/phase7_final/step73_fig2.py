"""Fig. 2 restyled for the journal column width; drawn only from results/phase4/tables/coverage_by_method.csv."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style
style.apply()
FAMS = ("tfim", "lfim", "xxz"); HORIZON = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
METHODS = ["sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim", "mp_pw", "ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp"]
C1, C2 = "#257de0", "#f47230"
BM = pd.read_csv("results/phase4/tables/coverage_by_method.csv")
fig, axs = plt.subplots(3, 3, figsize=(6.9, 7.0), sharey=True)
ypos = {m: len(METHODS) - 1 - i for i, m in enumerate(METHODS)}
cols = [("cov_pw", "cov_pw_ci_lo", "cov_pw_ci_hi", "(a) pointwise coverage"), ("cov_sim", "cp_lo", "cp_hi", "(b) simultaneous coverage"), ("width_norm", None, None, "(c) width / RMS(y)")]
data, worst = [], 0.0
for i, fam in enumerate(FAMS):
    ob = HORIZON[fam]
    for j, (vc, lc, hc, ttl) in enumerate(cols):
        ax = axs[i, j]
        for a, c, dy in ((0.1, C1, 0.17), (0.05, C2, -0.17)):
            g = BM[(BM.family == fam) & (BM.observable == ob) & np.isclose(BM.alpha, a)].set_index("method"); assert g.index.is_unique
            g = g.loc[METHODS]; y = np.array([ypos[m] + dy for m in METHODS])
            if lc: ax.hlines(y, g[lc], g[hc], color=c, lw=1.0, zorder=2)
            sc = ax.scatter(g[vc], y, s=11, color=c, edgecolor="white", linewidth=0.5, zorder=3, label=f"alpha = {a}")
            worst = max(worst, float(np.max(np.abs(sc.get_offsets()[:, 0] - g[vc].values))))
            for m in METHODS: data.append(dict(family=fam, observable=ob, alpha=a, method=m, panel=ttl[1], value=g.loc[m, vc], lo=g.loc[m, lc] if lc else np.nan, hi=g.loc[m, hc] if hc else np.nan))
            if j < 2: ax.axvline(1 - a, color=c, ls=(0, (3, 3)), lw=0.7, zorder=1)
        if i == 0: ax.set_title(ttl, loc="left")
        if j == 0:
            ax.set_yticks([ypos[m] for m in METHODS]); ax.set_yticklabels(METHODS); ax.set_ylabel(f"{fam.upper()} ({ob})")
        if j < 2: ax.set_xlim(0, 1.02)
        if i == 2: ax.set_xlabel("coverage" if j < 2 else "width")
        if i == 0 and j == 0: ax.legend(loc="lower left", frameon=False)
assert worst <= 1e-12, worst
fig.tight_layout(); style.save(fig, "fig2_coverage_width")
pd.DataFrame(data).to_csv("paper/figures/fig2_coverage_width_data.csv", index=False)
print(f"fig2 written; max |plot - table| = {worst:.1e}; rows {len(data)}")
