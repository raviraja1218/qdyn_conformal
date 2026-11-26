# Step 2.2 pilot validity report (preregistered Hamiltonians)
trajectories checked: 609 in 30 files

| check | result |
|---|---|
| counts match the pilot plan | PASS |
| no NaN or Inf | PASS |
| observables inside physical bounds | PASS |
| relative energy drift <= 1e-08 | PASS |
| norm error <= 1e-10 | PASS |
| t=0 observables equal analytic initial values (1e-12) | PASS |
| XXZ m_z constant (<= 1e-10) | PASS |
| padding and mask consistent | PASS |
| design: sizes, parameter domains, initial-state families per set | PASS |
| time grid and array shape per set (101 pts train/val/cal, 201 test/shifts) | PASS |
| provenance stamp complete in every file | PASS |
| stamped from clean committed code | PASS |
| pilot stage, ids unique (disjoint from full-data seeds) | PASS |
| 5 regenerated trajectories per family bit-identical | PASS |

Worst values: norm 2.67e-13, relative energy drift 2.73e-13, initial-observable error 3.33e-16, XXZ m_z range 5.66e-15

OVERALL: PASS