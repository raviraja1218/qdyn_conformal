# Step 2.2 pilot validity report
trajectories checked: 360 in 15 files

| check | result |
|---|---|
| counts match design (100 iid + 5 per shift, per family) | PASS |
| no NaN or Inf | PASS |
| observables inside physical bounds | PASS |
| energy drift <= 1e-08 | PASS |
| norm error <= 1e-10 | PASS |
| t=0 observables equal analytic initial values (1e-12) | PASS |
| XXZ m_z constant (<= 1e-10) | PASS |
| padding and mask consistent | PASS |
| time grid: 201 points, 0 to 10, step 0.05, in every file | PASS |
| provenance stamp complete in every file | PASS |
| stamped from clean committed code | PASS |
| pilot stage, ids unique (disjoint from full-data seeds) | PASS |
| 5 regenerated trajectories per family bit-identical | PASS |

Worst values: norm 2.60e-13, energy drift 3.83e-13, initial-observable error 2.66e-15, XXZ m_z range 3.38e-14

OVERALL: PASS