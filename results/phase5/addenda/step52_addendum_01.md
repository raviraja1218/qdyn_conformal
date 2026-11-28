# Step 5.2 addendum 01 (written 2026-11-28)

1. Locked SC-pw (src/uncertainty/conformal.py) pools calibration scores over (trajectory, time) pairs and stores one radius
   repeated over all times. The ACI run in aci_results.csv used the tau=5 slice of the ccal residuals instead; it is retained as a
   sensitivity analysis. The primary ACI result is aci_results_pooled.csv (score_set = pooled_ccal), whose static radius is the stored
   SC-pw radius (check printed in logs/step52_aci_pooled.log).
2. In weighted_vs_unweighted_S2.csv, the sc_pw rows used per-time scores (not the locked pooled rule); all weighted bands were infinite
   for every C, so those rows carry no information either way. SC-sim rows are unaffected.
3. ID SC-pw coverage declines with time (Phase 4 coverage_vs_tau.csv, TFIM m_z, alpha 0.1: bins 0..4 = 0.965, 0.917, 0.876, 0.861, 0.846),
   so part of the S1 SC-pw undercoverage sits on an ID late-time deficit; R5 contrast C2 measures that deficit.
4. ACI uses earlier-time labels and is not label-free; coverage obtained with infinite radii is reported with share_inf.
