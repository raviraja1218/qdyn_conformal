"""Fig. 5 legend (numbers from fig5_data.csv), merged with Fig. 1 to 4 into paper/figures/legends.md."""
import pandas as pd
d = pd.read_csv("results/phase5/tables/fig5_data.csv"); g = d.groupby("panel").n.agg(["min", "max"]); assert d.grey.sum() == 0
pw, sm = g.loc["pointwise_by_time"], g.loc["simultaneous_by_N"]
L5 = ("Conditional coverage of split-conformal bands near criticality, alpha = 0.10 (nominal 0.90), horizon observable. Rows are families. Left: pointwise coverage (SC-pw) by evolution-time bin; tau 0 to 5 is in distribution and tau 5 to 10 is shift S1 (white line). "
      "Right: simultaneous coverage (SC-sim) by system size (N = 8, 10, 12 in distribution; N = 14, 16, 18 shifted). Within each panel the three rows are bins of the Hamiltonian parameter, from near-critical to far: "
      "TFIM |hx-1| < 0.1, 0.1-0.25, >= 0.25; XXZ |d-1| < 0.1, 0.1-0.25, >= 0.25; LFIM hx < 0.35, 0.35-0.5, >= 0.5. Colour and number give the mean coverage (red below, grey at nominal 0.90, blue above). "
      f"Cells with fewer than 20 trajectories would be greyed; none occur. Trajectories per cell: {int(pw['min'])} to {int(pw['max'])} (left) and {int(sm['min'])} to {int(sm['max'])} (right). "
      "Cells are means without error bars; the preregistered contrasts C1 (near minus far) and C2 (late minus early) with Holm-adjusted bootstrap intervals are in the main text. Source data: fig5_conditional_heatmap_data.csv (Phase 5, unchanged).")
assert len(L5.split()) <= 350
txt = open("paper/figures/legends_fig1_4.md").read().rstrip("\n") + f"\n\n**Figure 5.** {L5}\n"
open("paper/figures/legends.md", "w").write(txt); print("Figure 5:", len(L5.split()), "words")
