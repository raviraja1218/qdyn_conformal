# Decision memo 06: Phase 6 trust-horizon design

Date: 2026-11-28. Governed by Amendment 7.

1. Labels: R3 and R4 (Amendment 1b) plus document 01 H4 (superseded) and H5.
2. The preregistered half-width signal depends on time only, so it is a fixed-horizon rule. It stays as preregistered and serves as the comparator. CQR-sim is an exploratory extra.
3. alpha = 0.10 primary, 0.05 secondary (both stored in the Phase 5 config).
4. Validated pairs: LFIM m_z, XXZ c_zz. Exploratory: TFIM m_z, XXZ m_z. Basis: tcal failing counts in `results/phase6/tables/tcal_failing_counts.csv`.
5. e0 is the initial-state energy, read at t = 0 through one guarded accessor.
6. Not yet done: step 6.1b creates the horizon store (needs write access to `data/predictions/horizons` only), then signals (6.2), CRC (6.3), K4 and K5 (6.4), figures and lock (6.5).
