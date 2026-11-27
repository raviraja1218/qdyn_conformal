# Step 2.4 audit report
trajectories audited: 22200

| check | passed / total |
|---|---|
| ID initial-state mixture within 4 sigma of 70/15/15 | 3 / 3 |
| ID parameters uniform on the domain (KS, smallest p over sets and axes) | 3 / 3 |
| ID test set has >= 30 Hamiltonian cells (cluster bootstrap) | 3 / 3 |
| S2: only sizes [14, 16]; ID parameter domain; ID initial-state families | 3 / 3 |
| S2N18: only sizes [18]; ID parameter domain; ID initial-state families | 3 / 3 |
| S3: ID sizes and ID initial-state families | 3 / 3 |
| S3: exactly one axis outside the ID domain, all inside the S3 envelope | 3 / 3 |
| S3: held-out regions equally represented | 3 / 3 |
| S4a vs ID initial states separable (random forest AUC) | 3 / 3 |
| S4a: no computational-basis, plus or Neel state; ID parameters and sizes | 3 / 3 |
| S4b: every state is a single domain wall; ID parameters and sizes | 3 / 3 |
| XXZ m_z constant in time for every trajectory (min fraction over sets) | 1 / 1 |
| count equals design | 30 / 30 |
| distance-to-critical bins [0,.05,.1,.2,.5] each >= 20 trajectories | 6 / 6 |
| energy density constant in time for every trajectory (min fraction over sets) | 3 / 3 |
| fraction within 0.1 of the critical value >= 15% | 10 / 10 |
| hx bins (4 equal) each >= 20 trajectories | 3 / 3 |
| nearest train neighbour: min distance > 0, median ratio to train-train in [0.5, 2] | 12 / 12 |
| no duplicate (family, N, parameters, initial state) tuple, within or across sets | 1 / 1 |
| no pilot trajectory reappears in the full data | 1 / 1 |
| no single-domain-wall initial state outside S4b (all other sets) | 3 / 3 |
| splits.json and shift_sets.json match the data and are disjoint | 3 / 3 |
| time window: train/val/cal store tau<=5 only; test and shifts reach tau=10 | 30 / 30 |
| trajectory ids unique | 1 / 1 |

## S3 margin outside the ID domain (parameter units)
```
family  s3_region   n  min_margin    p01  median  max_margin
  tfim          0 700      0.0001 0.0033  0.1259      0.2499
  lfim          0 350      0.0000 0.0023  0.0774      0.1497
  lfim          1 350      0.0003 0.0011  0.0514      0.1000
   xxz          0 350      0.0002 0.0012  0.1301      0.2499
   xxz          1 350      0.0011 0.0022  0.0522      0.0994
```

## Hamiltonian cells in the ID test set
```
family  n_cells  min_per_cell  median_per_cell  max_per_cell
  tfim       40             9             19.0            28
  lfim      100             1              7.0            15
   xxz      100             3              7.0            14
```

## Observables constant in time for more than 10% of trajectories (informational; documented conserved e and XXZ m_z excluded)
```
family   set obs  frac_const_in_time
  tfim    S2 m_x              0.8320
  tfim    S2 m_z              0.1380
  tfim S2N18 m_x              0.8400
  tfim S2N18 m_z              0.1700
  tfim    S3 m_x              0.8629
  tfim    S3 m_z              0.1786
  tfim   S4b m_x              1.0000
  tfim   S4b m_z              0.1169
  tfim  ccal m_x              0.8208
  tfim  ccal m_z              0.1917
  tfim  tcal m_x              0.8875
  tfim  tcal m_z              0.1583
  tfim  test m_x              0.8722
  tfim  test m_z              0.1722
  tfim train m_x              0.8444
  tfim train m_z              0.1674
  tfim   val m_x              0.8417
  tfim   val m_z              0.1681
   xxz    S2 m_x              0.8500
   xxz S2N18 m_x              0.8400
   xxz    S3 m_x              0.8486
   xxz   S4b m_x              1.0000
   xxz  ccal m_x              0.9083
   xxz  tcal m_x              0.8833
   xxz  test m_x              0.8500
   xxz train m_x              0.8597
   xxz   val m_x              0.8653
```

OVERALL: PASS