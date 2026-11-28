"""Fig. 1: pipeline schematic (no data plotted; box labels written to csv)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import style
plt.rcParams.update({"font.size": 7})
INK, FILL, EDGE = "#1f2933", "#eef2f7", "#52606d"
B = [("1  Spin chains", "TFIM, LFIM, XXZ\nopen chains\nN = 8, 10, 12\n(shift: N = 14-18)\nproduct states"),
     ("2  Exact dynamics", "exact diagonal-\nisation, Krylov\ntime evolution\nm_z, m_x, c_zz, e\ntau in [0, 10]"),
     ("3  Surrogates", "FNO (10 seeds),\nFNO-D, FNO-Q,\nDeepONet, GP\ntrained on\ntau <= 5"),
     ("4  Uncertainty", "split, Mondrian and\nCQR conformal;\nensemble, MC drop-\nout, quantile, GP\nccal and tcal sets"),
     ("5  Shift audit", "S1 longer time\nS2 system size\nS3 parameters\nS4 initial states\nK1 to K3"),
     ("6  Trust horizon", "conformal risk\ncontrol of a stop-\nping rule; signals:\nspread, drift,\nhalf-width; K4, K5")]
W, Hh, GAP, X0 = 1.0, 1.45, 0.17, 0.05
fig, ax = plt.subplots(figsize=(6.95, 2.1)); ax.set_xlim(0, 6.95); ax.set_ylim(0, 2.1); ax.axis("off")
for i, (t, s) in enumerate(B):
    x = X0 + i * (W + GAP)
    ax.add_patch(FancyBboxPatch((x, 0.3), W, Hh, boxstyle="round,pad=0.015,rounding_size=0.05", fc=FILL, ec=EDGE, lw=0.8, clip_on=False))
    ax.text(x + W / 2, 0.3 + Hh - 0.17, t, ha="center", va="center", fontweight="bold", color=INK, fontsize=6.5)
    ax.text(x + W / 2, 0.3 + Hh / 2 - 0.12, s, ha="center", va="center", color=INK, fontsize=6.0, linespacing=1.25)
    if i < len(B) - 1:
        ax.add_patch(FancyArrowPatch((x + W + 0.02, 1.02), (x + W + GAP - 0.02, 1.02), arrowstyle="-|>", mutation_scale=7, color=EDGE, lw=0.8))
ax.text(3.475, 0.1, "Output: coverage audit under shift and a certified trust horizon per surrogate prediction", ha="center", va="center", color=INK, fontsize=6.3, style="italic")
fig.subplots_adjust(0, 0, 1, 1); fig.savefig("paper/figures/fig1_pipeline.pdf"); fig.savefig("paper/figures/fig1_pipeline.png", dpi=300)
pd.DataFrame([dict(box=t, text=s.replace("\n", " ")) for t, s in B]).to_csv("paper/figures/fig1_pipeline_nodes.csv", index=False)
print("fig1 written")
