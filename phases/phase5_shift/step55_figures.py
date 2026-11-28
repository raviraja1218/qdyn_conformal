"""Step 5.5 part 1: Fig. 3, Fig. 5, Table 2 draft, built from saved Phase 5 tables and trajectory flags.
Every shift point in Fig. 3 is asserted equal to the corresponding row of the locked tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import beta

from shift_audit import conditional as K

TAB, FIG = Path("results/phase5/tables"), Path("results/phase5/figures")
FIG.mkdir(parents=True, exist_ok=True)
FAMS = ("tfim", "lfim", "xxz")
FN = {"tfim": "TFIM", "lfim": "LFIM", "xxz": "XXZ"}
HI = {"tfim": 0, "lfim": 0, "xxz": 2}
HN = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
ALPHAS = (0.1, 0.05)
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SER = (("sc_sim", 2, "SC-sim", "#257de0", "o"), ("mc_sim", 3, "MC-sim", "#f47230", "s"), ("cqr_sim", 5, "CQR-sim", "#00b894", "^"))
AXES = ("time", "size", "parameter", "initial state")
SHIFT = {"time": [("S1", "step52", "S1", "all", "s1")],
         "size": [("N=14", "step52", "S2", "N14", "w5"), ("N=16", "step52", "S2", "N16", "w5"), ("N=18", "step52", "S2N18", "all", "w5")],
         "parameter": [("S3", "step53", "S3", "all", "w5")],
         "initial state": [("S4a", "step53", "S4a", "all", "w5"), ("S4b", "step53", "S4b", "all", "w5")]}
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
                     "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
Z = {f: np.load(TAB / f"traj_flags_{f}.npz") for f in FAMS}
RUNS = {(f, t): np.load(TAB / f"shift_runs_{f}_{t}.npz") for f in FAMS for t in ("step52", "step53")}
TBL = pd.concat([pd.read_csv(TAB / "shift_coverage_time_size.csv"), pd.read_csv(TAB / "shift_coverage_param_state.csv")], ignore_index=True)


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


def fig3_data(alpha):
    ai, rows = ALPHAS.index(alpha), []
    for fam in FAMS:
        o = HI[fam]
        for ax in AXES:
            conds = [("ID", None)] + [(c[0], c[1:]) for c in SHIFT[ax]]
            for cond, spec in conds:
                for m, mi, name, _, _ in SER:
                    if spec is None:
                        v = Z[fam][f"sim|ID|{m}|{alpha}"][o]
                        n, mean = len(v), float(v.mean())
                        lo, hi = cp(int(round(mean * n)), n)
                        p05 = p95 = mean
                    else:
                        tag, lab, g, w = spec
                        z = RUNS[(fam, tag)]
                        blk = z[f"conf|{lab}|{g}|{w}"][o, mi, ai]
                        nn = z[f"nconf|{lab}|{g}|{w}"]
                        rep = blk[:, 1:, 1]
                        mean, (p05, p95) = float(np.nanmean(rep)), np.nanpercentile(rep, [5, 95])
                        n = int(nn[0])
                        lo, hi = cp(int(round(np.nanmean(blk[:, 0, 1]) * n)), n)
                        row = TBL[(TBL.kind == "conformal") & (TBL.family == fam) & (TBL.set == lab) & (TBL.group == g) & (TBL.window == w)
                                  & (TBL.observable == HN[fam]) & (TBL.method == m) & (TBL.alpha == alpha)]
                        assert len(row) == 1 and abs(row.cov_sim.iloc[0] - mean) < 1e-12, (fam, lab, g, m, alpha)
                    rows.append(dict(family=fam, axis=ax, condition=cond, method=name, alpha=alpha, n=n, mean=mean, p05=float(p05), p95=float(p95), cp_lo=lo, cp_hi=hi))
    return pd.DataFrame(rows)


def fig3(alpha, fname):
    D = fig3_data(alpha)
    D.to_csv(TAB / f"{fname}_data.csv", index=False)
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 6.2), sharey=True)
    for r, fam in enumerate(FAMS):
        for c, ax_name in enumerate(AXES):
            ax = axs[r, c]
            sub = D[(D.family == fam) & (D.axis == ax_name)]
            conds = list(dict.fromkeys(sub.condition))
            ax.axhline(1 - alpha, color=INK2, lw=0.8, zorder=1)
            ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            for j, (m, mi, name, col, mk) in enumerate(SER):
                for i, cond in enumerate(conds):
                    row = sub[(sub.condition == cond) & (sub.method == name)].iloc[0]
                    x = i + (j - 1) * 0.22
                    ax.plot([x, x], [row.p05, row.p95], color=col, lw=3.2, alpha=0.30, solid_capstyle="butt", zorder=2)
                    ax.plot([x, x], [row.cp_lo, row.cp_hi], color=col, lw=0.9, zorder=3)
                    ax.plot([x - 0.04, x + 0.04], [row.cp_lo] * 2, color=col, lw=0.9, zorder=3)
                    ax.plot([x - 0.04, x + 0.04], [row.cp_hi] * 2, color=col, lw=0.9, zorder=3)
                    ax.plot([x], [row["mean"]], marker=mk, ms=4.2, color=col, mec=SURF, mew=0.8, ls="none", zorder=4)
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels(conds, fontsize=6)
            ax.set_xlim(-0.6, len(conds) - 0.4)
            ax.set_ylim(-0.02, 1.03)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(ax_name.capitalize(), fontsize=7.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"{FN[fam]}\nsimultaneous coverage", fontsize=6.5)
            ax.text(0.02, 0.04, "abcdefghijkl"[r * 4 + c], transform=ax.transAxes, fontsize=7, fontweight="bold", color=INK)
    h = [Line2D([], [], marker=mk, ms=4.5, color=col, mec=SURF, ls="none", label=name) for _, _, name, col, mk in SER]
    h += [Line2D([], [], color=INK2, lw=0.8, label=f"nominal {1 - alpha:.2f}"),
          Line2D([], [], color=INK2, lw=3.2, alpha=0.30, label="5-95% over seeds and partitions"),
          Line2D([], [], color=INK2, lw=0.9, label="95% Clopper-Pearson, canonical split")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{fname}.{ext}", dpi=300)
    plt.close(fig)
    return D


PH_LAB = {"tfim": ["|hx-1|<0.1 (near)", "0.1-0.25", ">=0.25 (far)"], "xxz": ["|d-1|<0.1 (near)", "0.1-0.25", ">=0.25 (far)"],
          "lfim": ["hx<0.35", "0.35-0.5", "hx>=0.5"]}
TLAB = ["0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10"]


def fig5():
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.9, vmax=1.0)
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 5.6), gridspec_kw={"width_ratios": [10, 6]})
    rows = []
    for r, fam in enumerate(FAMS):
        z, o = Z[fam], HI[fam]
        Ma, Na = np.full((3, 10), np.nan), np.zeros((3, 10), int)
        for lab, bins in (("ID", range(5)), ("S1", range(5, 10))):
            tb, pb = z[f"tb|{lab}|sc_pw|0.1"][o], K.phase_bin(fam, z[f"meta|{lab}|params"])
            for p in range(3):
                idx = pb == p
                for b in bins:
                    Na[p, b] = idx.sum()
                    Ma[p, b] = np.nanmean(tb[idx, b]) if idx.sum() >= 20 else np.nan
        Ns = [8, 10, 12, 14, 16, 18]
        Mb, Nb = np.full((3, 6), np.nan), np.zeros((3, 6), int)
        for lab, vals in (("ID", [8, 10, 12]), ("S2", [14, 16]), ("S2N18", [18])):
            sim, Nv, pb = z[f"sim|{lab}|sc_sim|0.1"][o], np.asarray(z[f"meta|{lab}|N"]), K.phase_bin(fam, z[f"meta|{lab}|params"])
            for v in vals:
                for p in range(3):
                    idx = (Nv == v) & (pb == p)
                    j = Ns.index(v)
                    Nb[p, j] = idx.sum()
                    Mb[p, j] = sim[idx].mean() if idx.sum() >= 20 else np.nan
        for panel, M, Nn, cols, ttl in (("pointwise_by_time", Ma, Na, TLAB, "SC-pw pointwise coverage by time bin (tau)"),
                                        ("simultaneous_by_N", Mb, Nb, [f"N={n}" for n in Ns], "SC-sim simultaneous coverage by system size")):
            ax = axs[r, 0 if panel.startswith("pointwise") else 1]
            ax.imshow(np.ma.masked_invalid(M), cmap=cmap.with_extremes(bad="#f2f2f2"), norm=norm, aspect="auto")
            for p in range(3):
                for j in range(M.shape[1]):
                    if np.isnan(M[p, j]):
                        ax.text(j, p, f"n={Nn[p, j]}\n(n<20)" if Nn[p, j] > 0 else "-", ha="center", va="center", fontsize=4.5, color=INK2)
                    else:
                        rgb = cmap(norm(M[p, j]))[:3]
                        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                        ax.text(j, p, f"{M[p, j]:.2f}", ha="center", va="center", fontsize=5.5, color=INK if lum > 0.5 else "#ffffff")
                    rows.append(dict(family=fam, panel=panel, phase_bin=p, column=cols[j], value=M[p, j], n=int(Nn[p, j]), grey=bool(np.isnan(M[p, j]))))
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, fontsize=5.5)
            ax.set_yticks(range(3))
            ax.set_yticklabels(PH_LAB[fam], fontsize=5.5)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            if panel.startswith("pointwise"):
                ax.axvline(4.5, color=SURF, lw=3)
            for k in (0.5, 1.5):
                ax.axhline(k, color=SURF, lw=1.5)
            if r == 0:
                ax.set_title(ttl, fontsize=7)
            ax.text(-0.02, 1.05, f"{FN[fam]}", transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.25, 0.04, 0.5, 0.015])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 0.45, 0.9, 1.0])
    cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label("coverage (gray = nominal 0.90; red below, blue above); greyed cells have n < 20", fontsize=6)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.93, bottom=0.12, hspace=0.45, wspace=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig5_conditional_heatmap.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TAB / "fig5_data.csv", index=False)


def table2():
    K13 = pd.read_csv(TAB / "k1_k3_shift.csv")
    conds = [("S1", "S1", "all", "s1"), ("S2 N=14", "S2", "N14", "w5"), ("S2 N=16", "S2", "N16", "w5"), ("S2N18", "S2N18", "all", "w5"),
             ("S3", "S3", "all", "w5"), ("S4a", "S4a", "all", "w5"), ("S4b", "S4b", "all", "w5")]
    meths = (("sc_sim", "sim"), ("mc_sim", "sim"), ("cqr_sim", "sim"), ("sc_pw", "pw"), ("ensemble", "pw"), ("gp", "pw"))
    out = []
    for fam in FAMS:
        for cname, lab, g, w in conds:
            for m, typ in meths:
                r = TBL[(TBL.family == fam) & (TBL.set == lab) & (TBL.group == g) & (TBL.window == w) & (TBL.observable == HN[fam]) & (TBL.method == m) & (TBL.alpha == 0.1)]
                assert len(r) == 1, (fam, lab, g, w, m)
                r = r.iloc[0]
                out.append(dict(family=fam, condition=cname, method=m, coverage_type="simultaneous" if typ == "sim" else "pointwise",
                                coverage=r.cov_sim if typ == "sim" else r.cov_pw, cp_lo=r.cp_lo, cp_hi=r.cp_hi, width_over_rms=r.width_norm,
                                n=int(r.n_canonical), single_seed=bool(m == "gp")))
    T = pd.DataFrame(out)
    T.to_csv(TAB / "table2_draft.csv", index=False)
    md = ["# Table 2 (draft): coverage at alpha 0.1 on the horizon observable (nominal 0.90), mean over seeds and partitions; width = band width / RMS(y)\n"]
    for fam in FAMS:
        md += [f"\n**{FN[fam]} ({HN[fam]})**\n", "| shift | " + " | ".join(m for m, _ in meths) + " |", "|---|" + "---|" * len(meths)]
        for cname, *_ in conds:
            cells = []
            for m, typ in meths:
                r = T[(T.family == fam) & (T.condition == cname) & (T.method == m)].iloc[0]
                cells.append(f"{r.coverage:.3f} (w {r.width_over_rms:.2f})")
            md.append(f"| {cname} | " + " | ".join(cells) + " |")
    md += ["\nSC-sim, MC-sim, CQR-sim: simultaneous coverage. SC-pw, ensemble, GP: pointwise coverage. GP is seed 0 only.\n",
           "\n**Preregistered comparisons (raw p, Holm applied in Phase 7.2)**\n", "| comparison | axis | estimate | 95% CI | raw p (two-sided) |", "|---|---|---|---|---|"]
    for r in K13[(K13.scope == "mean_over_families") & (K13.role.isin(["K1 test", "K3 test"]))].itertuples():
        md.append(f"| {r.comparison} | {r.axis} | {r.estimate:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {r.p_two:.4f} |")
    (TAB / "table2_draft.md").write_text("\n".join(md) + "\n")


D1 = fig3(0.1, "fig3_shift_coverage")
D2 = fig3(0.05, "fig3_shift_coverage_alpha005")
fig5()
table2()
man = pd.DataFrame([
    dict(item="Fig. 3", file="figures/fig3_shift_coverage.png/pdf", source_table="tables/fig3_shift_coverage_data.csv", derived_from="shift_runs_*_step52/53.npz, traj_flags_*.npz; asserted equal to shift_coverage_time_size.csv and shift_coverage_param_state.csv"),
    dict(item="Fig. 3 alpha 0.05", file="figures/fig3_shift_coverage_alpha005.png/pdf", source_table="tables/fig3_shift_coverage_alpha005_data.csv", derived_from="same"),
    dict(item="Fig. 5", file="figures/fig5_conditional_heatmap.png/pdf", source_table="tables/fig5_data.csv", derived_from="traj_flags_*.npz (conditional_time.csv, conditional_size.csv, conditional_phase.csv are the descriptive tables)"),
    dict(item="Table 2 draft", file="tables/table2_draft.md", source_table="tables/table2_draft.csv", derived_from="shift_coverage_*.csv, k1_k3_shift.csv")])
man.to_csv(TAB / "figure_table_manifest.csv", index=False)
print("Fig. 3 points:", len(D1), "| alpha 0.05 points:", len(D2), "| all shift points asserted equal to locked tables")
print("figures:", sorted(p.name for p in FIG.iterdir()))
print(D1[(D1.alpha == 0.1) & (D1.method == "SC-sim")].pivot_table(index=["axis", "condition"], columns="family", values="mean", sort=False).round(3))
