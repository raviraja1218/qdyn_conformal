# Decision memo 07: ratio, zero-horizon and censoring rules (Phase 6)

Date: 2026-11-28. Written after the oracle summary (`results/phase6/tables/oracle_summary.csv`) was seen,
and before any signal, CRC or K4/K5 result exists. Under shift the error already exceeds epsilon at t = 0
for many trajectories (oracle horizon = -1), so the ratio of Amendment 1 section 6 needs a rule.

1. Horizon convention: the oracle horizon is the last time before the first exceedance; -1 means no trusted time.
   The certified horizon is the last time before the first t with s_g(t) >= lambda; -1 if s_g(0) >= lambda.
2. Fraction at or before the oracle (document 01 H5): certified horizon <= oracle horizon. A pair (-1, -1) counts as satisfied.
3. Certified-to-oracle ratio: computed only on trajectories with oracle horizon > 0. The fraction of trajectories with oracle horizon -1 is reported next to it for every view.
4. Censored trajectories (never exceed epsilon in the window) use the window end as the oracle horizon. The ratio is reported with and without them.
5. Loss: a trajectory with exceedance at t = 0 has loss 1 for every lambda (monotone, allowed).
6. Primary surrogate: each of the 10 FNO-P seeds separately, results averaged over seeds. The ensemble mean (row 10 of the oracle store) is a sensitivity analysis only.
