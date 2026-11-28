# Preregistration Amendment 7 (Phase 6 design freeze)

Date: 2026-11-28
Status: written before any Phase 6 evaluation set is read. It adds implementation detail to Amendment 1 section 6 and Amendment 3 A4. It changes no tolerance, threshold or comparison.

## 1. Hypothesis labels
R3 (conformal risk control of the stopping rule, comparison K5) and R4 (exploratory, energy drift vs ensemble spread by AUROC, comparison K4) are tested. Document 01 H4 (superseded form) and H5 are evaluated as in Amendment 1b section 2. Only K4 and K5 are tested, with raw p-values; Holm correction over the full K1-K5 family is done in Phase 7.

## 2. Task definition
- Tolerance epsilon = 0.05, absolute error, failure when error is strictly greater. Horizon observable: m_z (TFIM, LFIM), c_zz (XXZ). Secondary flag |e error| > 0.01. XXZ m_z is a sanity result only.
- Oracle horizon: last time before the first exceedance; trajectories that never exceed are censored at the end of their window and reported as such.
- Windows: calibration on tcal (tau <= 5); evaluation on ID test (tau <= 5), S1 (read to tau = 10), S2, S2N18, S3, S4a, S4b (tau <= 5).
- Stopping rule and loss as in Amendment 1 section 6: stop at the first t with s_g(t) >= lambda; loss 1 if the true error exceeded epsilon at some t <= the stop. CRC bound (n/(n+1)) mean L + 1/(n+1) <= alpha over the tcal groups, largest lambda. alpha = 0.10 is primary, alpha = 0.05 secondary. Unestimable cases (no lambda satisfies the bound) are reported as unestimable, never relaxed.
- Before use, the implementation is regression-tested against `qeval.metrics.crc_select` and `horizon_loss`, including the boundary convention (first t with s >= lambda versus last t with running maximum <= lambda).

## 3. Signals (computed from saved predictions only)
- (a) Ensemble spread: standard deviation across the 10 FNO-P seeds of the horizon observable, converted to a running maximum over time.
- (b) Time-varying interval half-width, Mondrian by time bin: the stored Phase 5 pointwise conformal half-width of the horizon observable per time bin. It is a function of time only, so its stopping time is identical for every trajectory (a fixed-horizon rule). It is reported as the fixed-horizon comparator and is not expected to separate trajectories.
- (c) Energy drift: |e_hat(t) - e0|, with e0 the energy density of the initial state (Amendment 1 section 6c). e0 is read at t = 0 only through `horizons.p6data.e0_known`; energy conservation of the labels is checked offline by a test.
- Exploratory extras, outside K4, K5 and any Holm family: CQR-sim half-width as a trajectory-specific half-width signal, and a shuffled-signal control.
- Only `horizons.p6data` may read labels or predictions. Phase 6 never reads train, val or ccal, and reads the open set tcal only for calibration.

## 4. Validated versus exploratory
A (family, observable) pair is validated only if the minimum rule (at least 30 groups and at least one failure group) holds for all 10 seeds on tcal. Otherwise it is exploratory and is not reported as validated. This was fixed after inspecting tcal failing counts (a calibration set, not an evaluation set): LFIM m_z and XXZ c_zz are validated; TFIM m_z (0 to 5 failing trajectories; 9 of 10 seeds meet the rule) and XXZ m_z (sanity) are exploratory.

## 5. Statistics
Cluster bootstrap over Hamiltonian cells, 2000 resamples, seed 20261126. AUROC informative when its cluster-bootstrap 95% interval excludes 0.5. Utility: certified-to-oracle horizon ratio and the fraction of trajectories whose certified stop is at or before the oracle horizon. Thresholds are never relaxed after results are seen.
