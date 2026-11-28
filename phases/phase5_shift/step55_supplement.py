"""Step 5.5 part 2: supplement tables and figures, built only from saved Phase 5 tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAB, FIG, SUP = Path("results/phase5/tables"), Path("results/phase5/figures"), Path("results/phase5/supplement")
SUP.mkdir(parents=True, exist_ok=True)
FAMS = ("tfim", "lfim", "xxz")
FN = {"tfim": "TFIM", "lfim": "LFIM", "xxz": "XXZ"}
HN = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})


def md(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


sections = ["# Phase 5 supplement (draft)\n", "All values are read from `results/phase5/tables/`; nothing is recomputed here. alpha = 0.1 unless stated; horizon observable per family (m_z for TFIM and LFIM, c_zz for XXZ).\n"]

# S1. coverage vs tau (conditional_time)
ct = pd.read_csv(TAB / "conditional_time.csv")
print("conditional_time sets:", sorted(ct.set.unique()), "| methods:", sorted(ct.method.unique()))
MS = [("sc_pw", "SC-pw", "#257de0", "o"), ("ensemble", "Ensemble", "#f47230", "s"), ("gp", "GP (seed 0)", "#00b894", "^")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
rows = []
for ax, fam in zip(axs, FAMS):
    ax.axhline(0.9, color=INK2, lw=0.8)
    ax.axvline(4.5, color=GRID, lw=1.0)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for m, name, col, mk in MS:
        d = ct[(ct.observable == HN[fam]) & (ct.alpha == 0.1) & (ct.method == m) & (ct.set.isin(["ID", "S1"])) & (~ct.trivial)]
        if fam != "xxz":
            pass
        d = d.sort_values("time_bin")
        d = d[d.n > 0]
        if len(d) == 0:
            continue
        ax.plot(d.time_bin, d.cov_pw, color=col, lw=1.6, marker=mk, ms=4, mec=SURF, mew=0.8, label=name)
        rows.append(d.assign(family=fam)[["family", "set", "method", "time_bin", "tau_range", "n", "cov_pw"]])
    ax.set_title(FN[fam], fontsize=7.5)
    ax.set_xlabel("time bin (tau 0-10)")
    ax.set_ylim(0, 1.03)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("pointwise coverage")
axs[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"figS1_coverage_vs_tau.{ext}", dpi=300)
plt.close(fig)
S1d = pd.concat(rows)
S1d.to_csv(TAB / "figS1_data.csv", index=False)
sections.append("## S1. Pointwise coverage versus time bin (ID tau<=5 left of the grey line, S1 tau in (5,10] right)\n\nFigure: `figures/figS1_coverage_vs_tau`. Data: `tables/figS1_data.csv`.\n")

# S2. coverage by N
cs = pd.read_csv(TAB / "conditional_size.csv")
print("conditional_size sets:", sorted(cs.set.unique()), "| groups:", sorted(cs.group.unique()), "| methods:", sorted(cs.method.unique()))
SM = [("sc_sim", "SC-sim", "#257de0", "o"), ("mc_sim", "MC-sim", "#f47230", "s"), ("cqr_sim", "CQR-sim", "#00b894", "^")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
rows = []
for ax, fam in zip(axs, FAMS):
    ax.axhline(0.9, color=INK2, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for j, (m, name, col, mk) in enumerate(SM):
        d = cs[(cs.family == fam) & (cs.observable == HN[fam]) & (cs.alpha == 0.1) & (cs.method == m) & (~cs.trivial) & (~cs.grey)].copy()
        d["N"] = d.group.str.extract(r"N(\d+)").astype(int)
        d = d.drop_duplicates("N").sort_values("N")
        x = d.N + (j - 1) * 0.3
        ax.vlines(x, d.cp_lo, d.cp_hi, color=col, lw=0.9)
        ax.plot(x, d.cov_sim, color=col, lw=1.2, marker=mk, ms=4, mec=SURF, mew=0.8, label=name)
        rows.append(d.assign(family=fam)[["family", "set", "method", "N", "n", "cov_sim", "cp_lo", "cp_hi"]])
    ax.set_title(FN[fam], fontsize=7.5)
    ax.set_xlabel("system size N")
    ax.set_xticks([8, 10, 12, 14, 16, 18])
    ax.set_ylim(-0.02, 1.03)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("simultaneous coverage")
axs[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"figS2_coverage_by_N.{ext}", dpi=300)
plt.close(fig)
pd.concat(rows).to_csv(TAB / "figS2_data.csv", index=False)
sections.append("## S2. Simultaneous coverage by system size (ID N=8-12, S2 N=14 and 16, S2N18), 95% Clopper-Pearson bars\n\nFigure: `figures/figS2_coverage_by_N`. Data: `tables/figS2_data.csv`.\n")

# S3 and S4 breakdowns as tables
for fname, ttl in (("s3_by_margin", "S3. Simultaneous coverage by distance to the ID domain"), ("s4_by_kind", "S4. Simultaneous coverage by initial-state kind")):
    d = pd.read_csv(TAB / f"{fname}.csv")
    print(fname, "groups:", sorted(d.group.unique()), "| sets:", sorted(d.set.unique()))
    sec = [f"## {ttl}\n", "SC-sim, alpha 0.1. Greyed groups (n<20) are listed with their n but their coverage is not interpreted.\n"]
    for fam in FAMS:
        x = d[(d.family == fam) & (d.observable == HN[fam]) & (d.alpha == 0.1) & (d.method == "sc_sim")]
        t = x[["set", "group", "desc", "n", "grey", "cov_sim", "cp_lo", "cp_hi"]].reset_index(drop=True)
        sec += [f"\n**{FN[fam]}**\n", md(t) + "\n"]
    sections.append("\n".join(sec))
    (SUP / f"{fname}_sc_sim.md").write_text("\n".join(sec) + "\n")

# ACI
a = pd.read_csv(TAB / "aci_results_pooled.csv")
g = a.groupby(["family", "alpha", "gamma", "mode", "uses_labels"], as_index=False).agg(
    cov_aci=("cov_aci", "mean"), cov_static=("cov_static", "mean"), share_inf=("share_inf", "mean"), max_gap=("gap", "max"), bound_ok_all=("bound_ok", "all"), seeds=("seed", "nunique"))
sections += ["## S5. ACI (pooled scores; uses earlier-time labels, so it is oracle-feedback and not label-free)\n", md(g) + "\n",
             "\nThe tau<=5 slice run is kept as a sensitivity file: `tables/aci_results.csv`. See `addenda/step52_addendum_01.md`.\n"]
print("ACI bound_ok for all rows:", bool(a.bound_ok.all()), "| rows", len(a))

# weights
w = pd.read_csv(TAB / "weights_diagnostics.csv")
sections += ["## S6. Weighted conformal diagnostics (disjoint supports: weights are an extrapolation)\n", md(w) + "\n"]

# accuracy seed spread
s = pd.read_csv(TAB / "accuracy_seed_values.csv")
sp = s.groupby(["family", "group", "observable"], as_index=False).agg(mean_relerr=("relerr", "mean"), min_relerr=("relerr", "min"), max_relerr=("relerr", "max"), seeds=("seed", "nunique"))
sections += ["## S7. Point error beside coverage: relative error by shift group, spread over seeds (Amendment 3 A1 definition)\n", md(sp, "{:.4f}") + "\n"]

# compound window descriptive
cw = pd.read_csv(TAB / "coverage_by_N.csv")
cw = cw[(cw.window == "w10") & (cw.alpha == 0.1) & (cw.method.isin(["sc_sim", "mc_sim", "cqr_sim"])) & (~cw.trivial)]
cw = cw[cw.apply(lambda r: r.observable == HN[r.family], axis=1)][["family", "set", "group", "method", "n_canonical", "cov_sim", "cp_lo", "cp_hi", "width_norm"]]
sections += ["## S8. Compound window w10 (tau<=10, ID and shift combined; descriptive only)\n", md(cw) + "\n"]

(SUP / "phase5_supplement.md").write_text("\n".join(sections) + "\n")
print("supplement written:", sorted(p.name for p in SUP.iterdir()))
