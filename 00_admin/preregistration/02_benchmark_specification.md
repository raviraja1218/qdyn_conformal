# Benchmark Hamiltonians and System-Size Specification

**Project:** Coverage Audit and Certified Trust Horizons for Neural-Operator Surrogates of Spin-Chain Quantum Dynamics

**Status:** Revised preregistration draft — Phase 1, Step 1.4.3

## 1. Benchmark scope

Three one-dimensional spin-1/2 Hamiltonian families are studied:

1. Transverse-field Ising model (TFIM).
2. Longitudinal-field Ising model.
3. XXZ spin chain.

All systems use open boundary conditions (OBC), hbar = 1, Pauli operators, and time-independent Hermitian Hamiltonians.

The interaction scale is fixed at J = 1. Time is represented by dimensionless tau = J*t. Hilbert-space dimension is D = 2^N.

## 2. Hamiltonians

### 2.1 Transverse-field Ising model

H = -J sum(i=1 to N-1) sigma_x(i) sigma_x(i+1)
    -hx sum(i=1 to N) sigma_z(i)

### 2.2 Longitudinal-field Ising model

H = -J sum(i=1 to N-1) sigma_z(i) sigma_z(i+1)
    -hx sum(i=1 to N) sigma_x(i)
    -hz sum(i=1 to N) sigma_z(i)

### 2.3 XXZ spin chain

H = J sum(i=1 to N-1) [
    sigma_x(i) sigma_x(i+1)
    + sigma_y(i) sigma_y(i+1)
    + Delta sigma_z(i) sigma_z(i+1)
] + hz sum(i=1 to N) sigma_z(i)

## 3. System-size allocation

| Role | N | Hilbert dimension |
|---|---|---|
| In-distribution training/validation/calibration/test | 8, 10, 12 | 256, 1,024, 4,096 |
| Larger-system shift S2 | 14, 16 | 16,384, 65,536 |

All three in-distribution sizes participate in the trajectory-group partition protocol. N=12 is not treated as an unseen-size test if it is represented in training.

N=14 and N=16 are reserved exclusively for S2. Their trajectories must not be used for model fitting, architecture selection, hyperparameter selection, calibration, or trust-threshold fitting.

Generalization across system sizes must be measured, not assumed.

## 4. Dimensionless Hamiltonian parameter domains

J is fixed at 1.

### 4.1 TFIM

- In-distribution training domain: hx/J in [0.5, 1.25].
- S3 held-out parameter region: hx/J in (1.25, 1.5].

### 4.2 Longitudinal-field Ising model

- In-distribution training domain: hx/J in [0.2, 0.65], hz/J in [-0.4, 0.4].
- S3 held-out parameter region: hx/J in (0.65, 0.8] or hz/J outside [-0.4, 0.4] but within [-0.5, 0.5].

### 4.3 XXZ

- In-distribution training domain: Delta in [0.5, 1.25], hz/J in [-0.4, 0.4].
- S3 held-out parameter region: Delta in (1.25, 1.5] or hz/J outside [-0.4, 0.4] but within [-0.5, 0.5].

Boundary points must be assigned unambiguously to one domain. S3 evaluation points must not enter training, validation, calibration, or model selection.

Parameter sampling must be recorded in the dataset manifest. Sampling distributions and exact sampled values must be frozen before trajectory generation.

## 5. Initial-state families

The in-distribution benchmark includes:

1. Computational-basis Z-product states, with bitstrings sampled and recorded.
2. X-polarized product state |+> tensor-product N.
3. Néel product states, including the two alternating orientations.

S4 holds out an entire random Bloch-product initial-state family. Each single-spin state is independently sampled on the Bloch sphere using a documented uniform-sphere sampling procedure. No S4 trajectory may enter training, validation, calibration, or model selection.

Exact initial-state vectors and generation seeds must be recorded.

## 6. Time protocol

Use dimensionless time tau = J*t.

- Training interval: tau in [0, 5].
- In-distribution evaluation interval: tau in [0, 5].
- S1 longer-time evaluation interval: tau in (5, 10].
- The initial reference grid uses uniform spacing delta_tau = 0.05.

The time grid must be represented explicitly in each trajectory record. The final numerical protocol must verify that the chosen solver tolerances resolve the dynamics at this spacing.

S1 uses the same eligible Hamiltonian and initial-state domains as the in-distribution benchmark, but evaluates beyond the training time interval.

## 7. Prediction targets and representation

The primary prediction target is the complete pure-state trajectory psi(t), represented by complex amplitudes in the computational basis.

The implementation may store complex tensors directly or use paired real and imaginary channels. The representation must be fixed before model training and used consistently across model families.

State-vector comparisons must be invariant to physically irrelevant global phase. For normalized states, fidelity is:

F(psi, psi_hat) = |<psi | psi_hat>|^2

The phase-invariant state distance is:

d(psi, psi_hat) = min_phi ||psi - exp(i*phi)*psi_hat||_2

The implementation must handle the zero-overlap edge case and document numerical safeguards.

Observable predictions, including local magnetization and energy density, are secondary evaluation targets. They must not silently replace the primary state-trajectory target.

## 8. Reference simulation and validation

Use exact diagonalization for feasible cases and sparse Krylov evolution where appropriate.

Each trajectory records:
- Hamiltonian family and parameters.
- N and boundary conditions.
- Initial-state family and exact state specification.
- Dimensionless time grid.
- Solver and numerical settings.
- Random seed.
- State norm and energy diagnostics.

Before accepting a reference trajectory, verify:
1. Hamiltonian Hermiticity.
2. State norm preservation.
3. Energy conservation for time-independent Hamiltonians.
4. Solver consistency on selected smaller-system cases.

Provisional reference tolerances:
- Maximum absolute state-norm deviation: 1e-8.
- Maximum relative energy drift: 1e-8, with a documented denominator safeguard when the initial energy is near zero.

These are reference-solver acceptance targets, not neural-surrogate accuracy thresholds. If a solver cannot meet them, the trajectory is rejected or the numerical protocol is revised before dataset generation.

## 9. Scope limitations

The initial benchmark excludes:
- Periodic boundary conditions.
- Open-system dynamics.
- Time-dependent Hamiltonians.
- Mixed quantum states.

No simulation results are asserted by this specification.

**Approval status:** Revised draft pending complete consistency audit.
