# Phase 2 lock note

Locked (UTC): 2026-11-27T04:01:52Z
Parent commit: 0c2ca075b6975c4530b5574971e19511af1f5bd2
Tag: phase2-locked
Verification: 31 checks passed, 0 failed (phases/phase2_data/lock_phase2.sh)
Hashes: locks/phase2.sha256 (98 files)

## Locked
configs, 00_admin/preregistration (including Amendments 2 and 3), 00_admin/decision_memo, src/simulation, src/qdata, src/qeval,
phases/phase2_data (scripts and tests), data (raw trajectories, splits, shift sets, metadata, pilot), results/phase2, locks/phase1.sha256.
Changes to any locked file need a new amendment and a new lock version.

## Not locked
src/qmodels/fno.py is rehearsal-grade and is replaced in Phase 3. The rehearsal results (results/phase2/*/rehearsal_*) come from a throwaway model.

## Dataset
22,200 trajectories (3 families x 7,400). ID per family: train 2,880, val 720, ccal 240, tcal 240, test 720 (N = 8, 10, 12).
Shifts per family: S1 reuses test on tau in (5, 10]; S2 500 (N = 14: 300, N = 16: 200); S2N18 100 (Amendment 2); S3 700; S4a 650; S4b 650.
train/val/ccal/tcal store tau <= 5 only; test and shift sets store tau <= 10. Test and shift sets are sealed in the loader (unseal=True).

## Findings that shape Phase 3 and later
- m_x is identically zero for about 85% of TFIM and XXZ trajectories; TFIM m_z is identically zero for anti-palindromic Z-bitstrings (about 17%); XXZ m_z and e are conserved.
- Amendment 3 defines pooled relative L2 error, the persistence baseline, trivial pairs, stratified reporting and the trust-horizon observable (m_z for TFIM and LFIM, c_zz for XXZ).
- LFIM and XXZ ID test sets have 100 Hamiltonian cells with a median of 7 trajectories; S3 results should be reported against the margin outside the ID domain.
- Rehearsal validity over 500 splits (calibration 240): conformal mean coverage 0.899-0.901 (target 0.90) and 0.950 (target 0.95); CRC horizon violation 0.098-0.099 (target 0.10).
- N = 18 generation took about 2 h with 4 workers and one batch was rebuilt after a worker died; the data are unaffected (every set passed the exact-ID audit).

## Phase 3 entry check
git describe --tags --exact-match phase2-locked
sha256sum -c locks/phase1.sha256 --quiet && sha256sum -c locks/phase2.sha256 --quiet && echo BOTH LOCKS OK
