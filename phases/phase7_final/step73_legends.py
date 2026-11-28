"""Figure legends (Fig. 1 to 4), numbers read from the tables; each legend at most 350 words."""
import json, pandas as pd
F3 = pd.read_csv("results/phase5/tables/fig3_shift_coverage_data.csv"); cfg = json.load(open("configs/phase6.json"))
from simulation import load_config
c = load_config()["counts"]; sc = c["shift_counts"]
n3 = F3[F3.method == "SC-sim"].groupby("condition").n.agg(lambda x: sorted(set(int(v) for v in x)))
n3s = "; ".join(f"{k} {v[0] if len(v) == 1 else '/'.join(map(str, v))}" for k, v in n3.items())
n_id = int(round(c["n_id_per_family"] * c["id_fractions"]["test"])); n_tcal = int(round(c["n_id_per_family"] * c["id_fractions"]["tcal"]))
n_s2 = sc["S2_N14"] + sc["S2_N16"] + sc["S2_N18"]; n_s4 = sc["S4a"] + sc["S4b"]
assert n_id == 720 and n_tcal == 240 and cfg["alphas"]["primary"] == 0.1
L = {}
L["Figure 1"] = ("Study pipeline. Three one-dimensional spin-1/2 chains (transverse-field Ising, longitudinal-field Ising and XXZ; open boundaries) are simulated exactly from product initial states at N = 8, 10 and 12; shift sets use N = 14, 16 and 18. "
  "Neural-operator surrogates (FNO with 10 seeds, FNO-D, FNO-Q, DeepONet, Gaussian process) are trained on tau <= 5. Prediction bands (split, Mondrian and CQR conformal; ensemble, MC-dropout, quantile-head and Gaussian-process bands) are calibrated on held-out trajectories (ccal, tcal) "
  "and audited under four shifts: S1 longer evolution time (tau in (5, 10]), S2 larger system size, S3 unseen Hamiltonian parameters and S4 unseen initial states. Conformal risk control of a stopping rule then yields a certified trust horizon for each prediction. K1 to K5 are the preregistered comparisons. "
  "The schematic plots no data; its box labels are in fig1_pipeline_nodes.csv.")
L["Figure 2"] = (f"Coverage and width of prediction bands on the in-distribution test set (canonical calibration split), horizon observable (m_z for TFIM and LFIM, c_zz for XXZ); n = {n_id} test trajectories per family, 10 seeds (Gaussian process: seed 0 only). "
  "Rows are families. Blue: alpha = 0.10; orange: alpha = 0.05; dashed lines mark the nominal level 1 - alpha. (a) Pointwise coverage with 95% bootstrap confidence intervals. (b) Simultaneous (whole-trajectory) coverage with 95% Clopper-Pearson intervals. (c) Mean band width divided by the RMS of y. "
  "Methods: sc, split conformal; mc, Mondrian-by-time-bin conformal; cqr, conformalised quantile regression (FNO-Q); mp, Mondrian by phase bin (exploratory); pw, pointwise; sim, simultaneous; ensemble, 10-seed ensemble band; mcdrop_gauss and mcdrop_quant, MC-dropout Gaussian and quantile bands; "
  "quantile_head and quantile_head_sorted, FNO-Q quantile heads (raw and sorted); gp, Gaussian process. Pointwise bands carry no trajectory-level guarantee. Source data: fig2_coverage_width_data.csv.")
L["Figure 3"] = ("Simultaneous coverage under distribution shift, alpha = 0.10 (nominal 0.90), horizon observable. Columns are shift axes (time: S1; size: N = 14, 16, 18; parameter: S3; initial state: S4a, S4b); rows are families. "
  "Markers: split conformal (SC-sim), Mondrian conformal (MC-sim) and CQR conformal (CQR-sim). Thick bars: 5th to 95th percentile over seeds and re-partitions; thin lines: 95% Clopper-Pearson interval on the canonical split; horizontal line: nominal level. "
  f"Trajectories per condition: {n3s}. Source data: fig3_shift_coverage_data.csv (Phase 5, unchanged).")
L["Figure 4"] = (f"Certified trust horizons for the validated families LFIM (m_z) and XXZ (c_zz) at alpha = 0.10 and tolerance epsilon = 0.05 (absolute error). A stopping rule halts at the first time its signal reaches a threshold chosen by conformal risk control on the calibration set tcal ({n_tcal} trajectories); the loss is 1 if the error exceeded epsilon at or before the stop. "
  "Signals: ensemble spread over 10 FNO seeds, energy drift, a time-only Mondrian half-width, and a fixed horizon (exploratory). Points are seed averages. "
  f"(a) Realized risk on the in-distribution test set (n = {n_id}) and shift axes (S1 n = {n_id}; S2 n = {n_s2}; S3 n = {sc['S3']}; S4 n = {n_s4}); error bars are 95% cluster-bootstrap intervals over Hamiltonian cells; dashed line, target alpha. "
  "(b) Fraction of trajectories whose certified stop falls at or before the oracle horizon (the last time before the first exceedance of epsilon), by evaluation set. (c) Pointwise AUROC of each signal for error > epsilon over (trajectory, time) pairs, 95% cluster-bootstrap intervals; dashed line, chance. "
  "The AUROC contains a shared time trend, and stops on S1 can be triggered at the tau = 5 splice. TFIM is exploratory (all seeds choose never to stop) and is not shown. Source data: fig4_risk_horizon_auroc_data.csv.")
for k, v in L.items(): assert len(v.split()) <= 350, (k, len(v.split()))
open("paper/figures/legends_fig1_4.md", "w").write("\n\n".join(f"**{k}.** {v}" for k, v in L.items()) + "\n")
for k, v in L.items(): print(f"{k}: {len(v.split())} words")
print("\nFig. 3 n per condition:", n3s)
