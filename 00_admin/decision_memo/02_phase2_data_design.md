# Phase 2 data design (step 2.1)
Source of truth: configs/phase2.json (hash recorded in every data file).
Hamiltonians (J=1, Pauli matrices, open boundaries):
- TFIM: H = -J sum sz sz - h sum sx
- LFIM: TFIM - g sum sz
- XXZ:  H = J sum (sx sx + sy sy + delta sz sz)   (no field: sum sz is conserved)
Observables: m_z, m_x, c_zz (nearest-neighbour mean over N-1 bonds), e = <H>/N.
Time grid: tau in [0,10], 201 points (dt=0.05). Model window [0,5]; S1 uses (5,10].
Initial states: train/cal/iid = product states in a cap (polar angle <= 60 deg about +z);
S4a = full-sphere states outside the cap; S4b = domain walls.

## Open decisions (resolve before step 2.3)
1. S3 definition: strong-field extrapolation (config default) vs held-out critical band. Follow the preregistration.
2. XXZ conserves m_z without a field: keep XXZ as is, add a field, or change its horizon target (amendment before data).
3. S1 reuses the iid calibration/test trajectories on tau in (5,10] (assumed).
4. N=16 counts and N=18 admission are decided by the step 2.2 timing table.
