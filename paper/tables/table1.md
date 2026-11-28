**Table 1. Accuracy bar and in-distribution coverage of the FNO-P surrogate (test set, tau <= 5, alpha = 0.10)**

| Family | Observable | FNO-P error, % (mean ± SD, 10 seeds) | 5% bar met | SC-sim coverage, nominal 0.90 (95% CP) | Width / RMS(y) |
|---|---|---|---|---|---|
| TFIM | m_z | 3.41 ± 0.31 | Yes | 0.890 [0.865, 0.912] | 0.256 |
| TFIM | m_x | 0.31 ± 0.05 | Yes | 0.900 [0.876, 0.921] | 0.024 |
| TFIM | c_zz | 6.86 ± 0.63 | No | 0.892 [0.867, 0.913] | 0.514 |
| TFIM | e † | 0.93 ± 0.05 | Yes | 0.894 [0.870, 0.916] | 0.061 |
| LFIM | m_z | 9.05 ± 1.10 | No | 0.906 [0.882, 0.926] | 0.584 |
| LFIM | m_x | 6.53 ± 0.23 | No | 0.916 [0.892, 0.935] | 0.503 |
| LFIM | c_zz | 2.58 ± 0.37 | Yes | 0.925 [0.903, 0.943] | 0.161 |
| LFIM | e † | 1.71 ± 0.44 | Yes | 0.902 [0.877, 0.922] | 0.074 |
| XXZ | m_z † | 1.46 ± 0.24 | Yes | 0.917 [0.896, 0.937] | 0.084 |
| XXZ | m_x | 0.78 ± 0.08 | Yes | 0.883 [0.858, 0.906] | 0.039 |
| XXZ | c_zz | 8.50 ± 0.43 | No | 0.913 [0.889, 0.932] | 0.696 |
| XXZ | e † | 1.59 ± 0.31 | Yes | 0.915 [0.892, 0.935] | 0.078 |

Error: pooled relative error, mean and SD over 10 seeds (results/phase3/tables/accuracy_bar_decision.csv). Coverage: simultaneous split-conformal (SC-sim), mean over 10 seeds, Clopper-Pearson 95% interval; width normalised by RMS(y) (results/phase4/tables/coverage_by_method.csv).
† pair flagged trivial in the Phase 3 accuracy table.
