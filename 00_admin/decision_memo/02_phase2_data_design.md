# Phase 2 data design (frozen at step 2.3 design freeze)
Source of truth: configs/phase2.json (its sha256 is stamped in every data file).
Draft v1 of this design used non-preregistered Hamiltonian conventions and a "cap" initial-state
distribution. It was superseded before any full data existed; the v1 pilot was archived unused.

## Hamiltonians (doc 02, J = 1, Pauli matrices, open boundaries)
- TFIM: H = -J sum XX - hx sum Z
- LFIM: H = -J sum ZZ - hx sum X - hz sum Z
- XXZ:  H = J sum (XX + YY + Delta ZZ) + hz sum Z   (sum Z conserved, so m_z is exactly constant)
Observables: m_z, m_x, c_zz (nearest-neighbour mean over N-1 bonds), e = <H>/N.
Energy tolerance is relative: |e(t)-e(0)| / max(|e(0)|, 0.01) <= 1e-8 (floor = documented safeguard).

## Parameters (doc 02, section 4); sampling uniform on the closed ID domain
TFIM hx [0.5,1.25]; LFIM hx [0.2,0.65], hz [-0.4,0.4]; XXZ Delta [0.5,1.25], hz [-0.4,0.4].
S3 (half-open (lo,hi], single-axis, regions alternate by index): TFIM hx (1.25,1.5];
LFIM hx (0.65,0.8] or |hz| (0.4,0.5]; XXZ Delta (1.25,1.5] or |hz| (0.4,0.5].

## Initial states
ID (train, val, ccal, tcal, test, S2, S3): 70% random Z bitstrings with single-domain-wall
bitstrings excluded, 15% |+>^N, 15% Neel (two orientations). S4a: uniform-sphere Bloch product
states. S4b: single domain walls (random position and orientation), held out.

## Splits per family (doc 03 / Amendment 1: 60/15/10/15, calibration 5/5)
N_ID = 4800: train 2880, val 720, conformal calibration 240, trust-signal calibration 240, test 720.
Each set cycles N = 8, 10, 12 (stratified). Shifts: S2 N=14 x300, N=16 x200, N=18 x100 (Amendment 2);
S3 x700, S4a x650, S4b x650. S1 reuses test trajectories on tau in (5,10].
Time windows: train, val, ccal, tcal store tau <= 5 (101 points); test and all shift sets store tau <= 10 (201).
Hamiltonian cells (cluster bootstrap): TFIM 40 bins on hx; LFIM 10x10; XXZ 10x10.
