# Decision memo 10: outcome rules for the R3 (risk control) and R4 (AUROC) tables

Date: 2026-11-28. Written after K4 (step 6.4a) was seen and before any K5, placebo or outcome value exists. The R4 rule below was therefore fixed after the K4 numbers; it restates the plan rule "falsified if spread is at least as good" and does not depend on a threshold.

R3 / risk control (document 01 sense: hypothesis H3 of the report, Amendment 1 section 7), for alpha = 0.10 and 0.05 separately, validated families only (LFIM, XXZ):
 (a) in distribution, for each family and each preregistered signal, the mean realized risk over the 200 re-partitions is not above alpha by more than 1.96*sqrt(alpha(1-alpha)/720);
 (b) per shift axis (S1, S2 = S2+S2N18, S3, S4 = S4a+S4b), pooled K5 = gap(spread) - gap(drift) has positive point estimate; the interval and the raw p-value are reported beside it;
 (c) collapse on an axis: for every family, every preregistered signal and every set of the axis, the lower 95% cluster-bootstrap bound of the realized risk exceeds alpha.
 Category: supported = (a) holds everywhere, (b) positive on all four axes, no collapse on any axis; falsified = (b) positive on no axis, or collapse on every axis; otherwise partially supported. Components are listed whatever the category.
R4 / AUROC (exploratory): pooled validated K4 = AUROC(drift) - AUROC(spread) on test_id. Supported if positive with a 95% interval above 0; falsified if not positive (spread at least as good); otherwise inconclusive. Shift views and TFIM are listed alongside, TFIM labelled exploratory.
Realized-risk intervals are cluster bootstrap over cells (not Clopper-Pearson, which does not apply to a seed-averaged non-binary loss). This is a deviation from the Phase 6 plan Q9.
K4 placebo: within each (family, view), the drift and spread signals are swapped in a random half of the cells, 200 draws, seed-0 surrogate, 1000 resamples per draw; the false-positive rate of the bootstrap interval must lie in the 95% binomial band around 0.05. If not, both runs are shown and nothing is redrawn. (Permuting the outcomes would leave the shared time trend of signal and error and is not a valid null for the difference.)
