# Phase 2 data format (qdyn_conformal)
Layout: data/raw_trajectories/<family>/<set>/batch_NNNN.npz; families tfim, lfim, xxz.
Sets: train, val, ccal (conformal calibration), tcal (trust-signal calibration), test, S2 (N=14,16),
S2N18 (N=18), S3, S4a, S4b. S1 = test trajectories on tau in (5,10] (see shift_sets.json).
Conventions: J=1, hbar=1, Pauli matrices, open boundaries, tau=J*t, grid step 0.05.
Hamiltonians: TFIM -J sum XX - hx sum Z; LFIM -J sum ZZ - hx sum X - hz sum Z;
XXZ J sum (XX+YY+Delta ZZ) + hz sum Z.
Arrays per file (n = trajectories in the file, T = 101 for train/val/ccal/tcal and 201 otherwise):
- traj_id (n,) str: '<stage>-<family>-<set>-<index>'; index (n,) int; seed = SeedSequence(master_seed,
  spawn_key=(stage_id, family_id, set_id, index)) with ids in provenance.
- N (n,) int16; params (n,4) float64 columns [J, hx, hz, delta] (NaN if unused by the family)
- theta, phi (n,18) float64: per-site Bloch angles of the initial product state, padded; mask (n,18) bool
- init_kind (n,) str in {zbits, plus, neel, sphere, domainwall}; s3_region (n,) int8 (-1 outside S3)
- obs (n,T,4) float64: columns [m_z, m_x, c_zz, e]; e = <H>/N; times (T,) shared
- norm_err_max (n,) float64; cell_id (n,) str Hamiltonian cell label
- provenance: 0-d str JSON with simulator commit, config sha256, master seed, stage, family, set,
  tolerances, solver settings, boundary conditions, software versions, creation time.
Splits and shift membership: data/splits/splits.json, data/shift_sets/shift_sets.json.
