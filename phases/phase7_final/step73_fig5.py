"""Redraw Fig. 5 from its locked data table with the row-label overlap fixed.
Reads paper/figures/fig5_conditional_heatmap_data.csv (unchanged). Same cmap, norm, bins, values.
Does not import or modify the locked Phase 5 script."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pathlib import Path

FIG = Path("paper/figures")
d = pd.read_csv(FIG / "fig5_conditional_heatmap_data.csv")
FAMS = ("tfim", "lfim", "xxz")
FN = {"tfim": "TFIM", "lfim": "LFIM", "xxz": "XXZ"}
INK, INK2, SURF = "#191919", "#666666", "#ffffff"
PH_LAB = {"tfim": ["|hx-1|<0.1 (near)", "0.1-0.25", ">=0.25 (far)"],
          "xxz": ["|d-1|<0.1 (near)", "0.1-0.25", ">=0.25 (far)"],
          "lfim": ["hx<0.35", "0.35-0.5", "hx>=0.5"]}
TLAB = ["0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10"]
NLAB = [f"N={n}" for n in (8, 10, 12, 14, 16, 18)]
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": SURF})
cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
norm = TwoSlopeNorm(vmin=0.0, vcenter=0.9, vmax=1.0)

fig, axs = plt.subplots(3, 2, figsize=(7.2, 5.6), gridspec_kw={"width_ratios": [10, 6]})
placed = 0
for r, fam in enumerate(FAMS):
    for c, (panel, cols, ttl) in enumerate((
            ("pointwise_by_time", TLAB, "SC-pw pointwise coverage by time bin (tau)"),
            ("simultaneous_by_N", NLAB, "SC-sim simultaneous\ncoverage by system size"))):
        sub = d[(d.family == fam) & (d.panel == panel)]
        M, Nn = np.full((3, len(cols)), np.nan), np.zeros((3, len(cols)), int)
        for _, row in sub.iterrows():
            j = cols.index(row["column"]); p = int(row["phase_bin"])
            M[p, j] = row["value"]; Nn[p, j] = int(row["n"]); placed += 1
        ax = axs[r, c]
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap.with_extremes(bad="#f2f2f2"), norm=norm, aspect="auto")
        for p in range(3):
            for j in range(len(cols)):
                if np.isnan(M[p, j]):
                    ax.text(j, p, f"n={Nn[p, j]}\n(n<20)" if Nn[p, j] > 0 else "-", ha="center", va="center", fontsize=4.5, color=INK2)
                else:
                    rgb = cmap(norm(M[p, j]))[:3]
                    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                    ax.text(j, p, f"{M[p, j]:.2f}", ha="center", va="center", fontsize=5.5, color=INK if lum > 0.5 else "#ffffff")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=5.5)
        ax.set_yticks(range(3))
        if c == 0:
            ax.set_yticklabels(PH_LAB[fam], fontsize=5.5)
            ax.text(-0.02, 1.05, FN[fam], transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right")
        else:
            ax.set_yticklabels([])   # rows are shared with the left panel; labels here overlapped it
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        if c == 0:
            ax.axvline(4.5, color=SURF, lw=3)
        for k in (0.5, 1.5):
            ax.axhline(k, color=SURF, lw=1.5)
        if r == 0:
            ax.set_title(ttl, fontsize=7)
assert placed == len(d) == 144, (placed, len(d))
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cax = fig.add_axes([0.25, 0.04, 0.5, 0.015])
cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 0.45, 0.9, 1.0])
cb.ax.tick_params(labelsize=6, length=2)
cb.set_label("coverage (gray = nominal 0.90; red below, blue above); greyed cells have n < 20", fontsize=6)
fig.subplots_adjust(left=0.2, right=0.98, top=0.89, bottom=0.12, hspace=0.45, wspace=0.08)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"fig5_conditional_heatmap.{ext}", dpi=300)
plt.close(fig)
print("fig5 redrawn from", len(d), "table rows")
