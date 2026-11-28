# Phase 3 addendum 01 (after tag phase3-locked)
Written after the lock. The locked completion report (phases/phase3_models/phase3_completion_report.md) is not edited. Corrections:
1. FNO-Q vs FNO-P: mixed, not "slightly better". On ID test at tau <= 5 FNO-Q is better on TFIM m_z, m_x, c_zz and LFIM m_x, c_zz, and slightly worse on LFIM m_z (0.0910 vs 0.0905). Within seed spread.
2. GP vs FNO: "much weaker" holds on ID test only. Under shift at tau <= 5 the GP beats FNO-P on LFIM c_zz (S4b 0.034 vs 0.164) and LFIM e (ratios 0.005 to 0.25). See tables/variant_comparison.csv.
3. S1 (tau 5-10): "fails for all models" is too broad. Errors are 30-90% for m_z, m_x and TFIM c_zz. LFIM c_zz stays near 6% and e below 3%. TFIM c_zz S1 error (0.93) is below persistence (3.69): the bar is failed, persistence is beaten.
4. The first sanity fit (logs/sanity_run.txt) failed for TFIM and LFIM. Its follow-up is logs/sanity_final.txt (last lines below).
5. There is no determinism_test.txt. The determinism result (max relative difference 0.0 in all families, PASS) is in logs/sanity_run.txt.
6. Gate line wording: 18 UNSEAL lines = 6 sealed sets x 3 families.
No number, table, checkpoint or prediction changed.

## logs/sanity_final.txt (last 20 lines)
```
  family    enc  relerr_m_z  relerr_m_x  relerr_c_zz  relerr_e    seconds  passed
0   tfim  motif    0.002559    0.003269     0.002584  0.002424  69.043640    True
1   lfim  motif    0.002473    0.002380     0.002616  0.002681  68.437986    True
2    xxz  motif    0.002597    0.001789     0.002773  0.001834  69.381605    True
determinism: {'tfim': 0.0, 'lfim': 0.0, 'xxz': 0.0} PASS
SANITY FINAL (2000 epochs, <2%): PASS
```
