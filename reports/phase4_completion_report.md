# Phase 4 completion report: uncertainty on exchangeable data (RQ1)

## 1. Summary

- Resolution of R1 (tested with H2): **supported**. Part (a): conformal inside the binomial band in all three families = True. Part (b): at least one ensemble or MC-dropout cell more than 3 pp from nominal = True.
- K1 pooled, alpha 0.1: estimate -0.0314, 95% CI [-0.0376, -0.0209], raw p 0.0010 (Holm applied in Phase 7.2).
- K2 pooled, alpha 0.1: estimate +0.0295, 95% CI [+0.0288, +0.0303], raw p 0.0010 (Holm applied in Phase 7.2).
- H1 (accuracy hypothesis) is not resolved here; it is resolved in Phase 7. Source: `tables/r1_h2_outcome.csv`, `tables/k1_k2_id.csv`.

## 2. Steps, commits and tags

```
a205bcd 4.5 phase 4 locked (tables reproduced identically on full re-run)
b71bdff 4.5a figures, supplement table, interface check
8e0d0f9 4.4 coverage statistics, R1/H2 resolved
db7b726 4.3 conformal intervals (443,808 rows, validity 480/480, checks PASS)
24df2c7 4.2 heuristic intervals (144 cells, checks PASS)
13ff7e8 4.1 design frozen, code test passed (Amendment 5, memo 04, phase4 config, uncertainty code)
938c55d 3.5 addendum 02: preregistration cross-check (sanity, F1, H1, K family)
f364645 3.5 addendum 01: post-lock report corrections
ac18281 3.5 phase 3 locked
07c4067 3.4 predictions generated and evaluated: accuracy tables, data checklist, six figures
352af84 3.4 Amendment 4d: FNO window pass on the training grid (incident), metrics splice
d08f02f 3.4 Amendment 4c: label export at unseal time, atomic prediction writes

phase4-locked
step4.1-design-frozen
step4.2-locked
step4.3-locked
step4.4-locked
step4.5a-done
```

## 3. Results (number and source file)

### 3.1 R1 / H2, part (a): SC-sim around FNO-P, mean over 200 re-partitions x 10 seeds (`tables/r1_h2_outcome.csv`)

| family | observable | alpha | mean simultaneous coverage | binomial band | inside | share of partitions inside |
|---|---|---|---|---|---|---|
| lfim | c_zz | 0.05 | 0.9503 | [0.9341, 0.9659] | True | 0.69 |
| lfim | c_zz | 0.1 | 0.9008 | [0.8781, 0.9219] | True | 0.68 |
| lfim | m_x | 0.05 | 0.9497 | [0.9341, 0.9659] | True | 0.71 |
| lfim | m_x | 0.1 | 0.8998 | [0.8781, 0.9219] | True | 0.68 |
| lfim | m_z | 0.05 | 0.9502 | [0.9341, 0.9659] | True | 0.68 |
| lfim | m_z | 0.1 | 0.9002 | [0.8781, 0.9219] | True | 0.67 |
| tfim | c_zz | 0.05 | 0.9501 | [0.9341, 0.9659] | True | 0.67 |
| tfim | c_zz | 0.1 | 0.9003 | [0.8781, 0.9219] | True | 0.65 |
| tfim | m_x | 0.05 | 0.9509 | [0.9341, 0.9659] | True | 0.67 |
| tfim | m_x | 0.1 | 0.9008 | [0.8781, 0.9219] | True | 0.65 |
| tfim | m_z | 0.05 | 0.9482 | [0.9341, 0.9659] | True | 0.68 |
| tfim | m_z | 0.1 | 0.8975 | [0.8781, 0.9219] | True | 0.68 |
| xxz | c_zz | 0.05 | 0.9498 | [0.9341, 0.9659] | True | 0.67 |
| xxz | c_zz | 0.1 | 0.9003 | [0.8781, 0.9219] | True | 0.65 |
| xxz | m_x | 0.05 | 0.9494 | [0.9341, 0.9659] | True | 0.66 |
| xxz | m_x | 0.1 | 0.8981 | [0.8781, 0.9219] | True | 0.63 |

### 3.2 Part (b): heuristics more than 3 pp from nominal, non-trivial pairs (`tables/r1_h2_outcome.csv`)

| method | cells missed | role |
|---|---|---|
| ensemble | 12 / 16 | counts toward (b) |
| mcdrop_gauss | 13 / 16 | counts toward (b) |
| mcdrop_quant | 12 / 16 | counts toward (b) |
| quantile_head | 14 / 16 | descriptive |
| quantile_head_sorted | 14 / 16 | descriptive |
| gp | 5 / 16 | descriptive |

### 3.3 Horizon observable, alpha 0.1, canonical split (`tables/coverage_by_method.csv`)

Columns: pointwise coverage / simultaneous coverage / width divided by RMS of y.

| method | TFIM m_z | LFIM m_z | XXZ c_zz |
|---|---|---|---|
| sc_pw | 0.892 / 0.475 / 0.10 | 0.903 / 0.571 / 0.25 | 0.915 / 0.432 / 0.29 |
| sc_sim | 0.989 / 0.890 / 0.26 | 0.986 / 0.906 / 0.58 | 0.995 / 0.913 / 0.70 |
| mc_sim | 0.989 / 0.887 / 0.24 | 0.988 / 0.923 / 0.50 | 0.995 / 0.918 / 0.69 |
| cqr_pw | 0.895 / 0.486 / 0.08 | 0.901 / 0.580 / 0.22 | 0.917 / 0.442 / 0.26 |
| cqr_sim | 0.990 / 0.897 / 0.22 | 0.985 / 0.902 / 0.51 | 0.996 / 0.924 / 0.65 |
| ensemble | 0.895 / 0.080 / 0.06 | 0.868 / 0.157 / 0.13 | 0.818 / 0.009 / 0.14 |
| mcdrop_gauss | 0.809 / 0.339 / 0.07 | 0.692 / 0.304 / 0.09 | 0.657 / 0.222 / 0.10 |
| quantile_head | 0.627 / 0.007 / 0.03 | 0.467 / 0.005 / 0.03 | 0.381 / 0.002 / 0.03 |
| gp | 0.925 / 0.574 / 0.42 | 0.876 / 0.636 / 0.80 | 0.893 / 0.236 / 0.50 |

GP is single-seed (seed 0). Pointwise bands do not give trajectory-level coverage; only the simultaneous and time-scaled constructions do.

### 3.4 Re-partition distribution (`tables/repartition_distribution.csv`)

SC-sim, non-trivial pairs: share of single partitions inside the binomial band ranges 0.63 to 0.71 (a valid method sits near 0.67); realised SD 0.0156 to 0.0241.

## 4. Gate checklist

| item | state |
|---|---|
| Phase 1 to 3 checksums verified at entry (4.1) | PASS |
| Exchangeability and cell-structure checks (4.1) | PASS |
| Code test on the pilot (4.1) | PASS |
| Guard tests (no tcal, shift set or label beyond tau = 5) | PASS (35 tests; see `phases/phase4_uncertainty/tests`) |
| Heuristic intervals, all cells (4.2) | PASS |
| Conformal intervals and 200 re-partitions, validity check (4.3) | PASS |
| R1 resolved as frozen; tables complete and regenerate from saved files (4.4) | PASS |
| Figures match tables (4.5) | PASS |
| apply_band interface check on one shift set (4.5) | PASS |

Lock: `locks/phase4.sha256` and `locks/phase4_lock_note.md` (tag `phase4-locked`, commit a205bcd). This report is derived from the locked tables and sits outside the lock.

## 5. Problems met and how they were resolved

- A pilot coverage flag was sampling noise (realised coverage has SD 1.9 pp at n = 240); this is why the decision rule uses many re-partitions.
- Raw FNO-Q quantile heads cross in at most 0.7% of cells; crossing is reported, not repaired, with a sorted sensitivity row.
- Phase 3 made `data/predictions` read-only; `data/predictions/intervals` needed `chmod u+w`; the Phase 3 lock was re-verified afterwards.
- Test file names clashed with Phase 3 (`test_guard.py`); renamed to `test_p4_guard.py` and `test_p4_uncertainty.py`.
- The interface check first passed a literal shift-set name; the guard test caught it and the name now lives only in `p4data.py`.

## 6. Paths

- Interval and parameter files: `data/predictions/intervals/{family}/` (outside git, hashed in `locks/phase4.sha256`).
- Tables: `results/phase4/tables`; figures: `results/phase4/figures`; logs: `results/phase4/logs`.
- Code: `src/uncertainty`, `phases/phase4_uncertainty`; config `configs/phase4.json`; preregistration `00_admin/preregistration/14_amendment_5.md`.

## 7. Handover to Phases 5 and 6

- Phase 5 reads the saved band parameters through `uncertainty.conformal.apply_band`; the interface check shows it runs on shift-set predictions.
- Calibration labels stop at tau = 5, so trust horizons beyond tau = 5 rest on extrapolated bands (Phase 6 caveat).
- TFIM tolerance 0.05 has 0 to 5 failing tcal trajectories per seed, so Phase 6 risk control there is thin.
- Expect wide, heterogeneous intervals for pairs that miss the 5% accuracy bar.

## 8. Caveats

- Coverage is marginal over (trajectory, time) for pointwise bands and per trajectory for simultaneous bands; no conditional guarantee is claimed (per-kind and per-phase-bin tables are informational).
- GP has seed 0 only. K1 and K2 are from the canonical split with a cluster bootstrap over Hamiltonian cells (2000 resamples); p-values are raw.
- `val` was used for the time scaling sigma(t); it is disjoint from `ccal` and `test`.

