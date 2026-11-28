# Step 5.4 deviations and notes (2026-11-28)

1. Placebo (200 draws, preregistered): XXZ simultaneous gave 3 of 200 false positives (1.5%), below the 2.0 to 8.0% band, so the rule
   "all cells inside the band" fails for that cell (5 of 6 pass). The deviation is on the conservative side. No re-draw to reach a pass.
   A 1000-draw supplement (placebo_test_supplement.csv) is labelled post hoc.
2. K1 ID regression against Phase 4: SC-pw pointwise coverage matches to 1e-16; the ensemble differs by 4.5e-5 (TFIM), 2.0e-3 (LFIM),
   1.8e-3 (XXZ) because Phase 5 uses its own frozen ensemble stream (spawn_key (5, family_id, 1, set_index)). The K1 estimate
   differences equal these ensemble differences. Estimator unchanged.
3. ACI: aci_results.csv used the tau=5 slice of the ccal residuals (sensitivity); aci_results_pooled.csv uses the locked pooled SC-pw
   scores and is the primary ACI result (see step52_addendum_01.md).
4. weighted_vs_unweighted_S2.csv: sc_pw rows used per-time scores, not the locked pooled rule; all weighted S2 bands were infinite.
5. Weighted S3 per-region rows are fitted within region and are 91 to 97% infinite; only the pooled "all" fit is used for K3 and rule (c).
6. H3 efficiency (SC-sim width / RMS of y): the SC-sim band width is fixed, so this ratio changes only through the RMS of y on the shifted set.

7. Placebo supplement (1000 draws, post hoc, placebo_test_supplement.csv): false-positive rates 5.2 to 6.4% (pooled 5.75%). Two cells
   (TFIM pointwise and XXZ simultaneous, 6.4%) sit one count above the 6.35% bound. The 1.5% XXZ simultaneous rate in the preregistered
   200-draw run was Monte Carlo noise. The cluster bootstrap with 40 to 100 cells is mildly liberal (about 1 percentage point). Every
   p-value that drives a conclusion (C2 contrasts, K1, K3) is at the bootstrap floor, so none depends on this. The preregistered placebo
   criterion is recorded as not strictly met, with both runs shown.
