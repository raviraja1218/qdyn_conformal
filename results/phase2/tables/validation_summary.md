# Step 2.1 validation summary
simulator commit: a384431  config sha256: 859792fa3d339e4ccaa4ea9a1ae2018a70942353f50884d12e317ad98e1e1db2

| family | n cfg | max norm err | max energy drift | max dense diff | max qutip diff | XXZ m_z range | PASS |
|---|---|---|---|---|---|---|---|
| lfim | 35 | 4.36e-14 | 4.76e-14 | 4.80e-14 | 2.24e-10 | 9.90e-01 | PASS |
| tfim | 35 | 5.32e-14 | 7.00e-14 | 6.55e-14 | 2.52e-10 | 6.54e-01 | PASS |
| xxz | 35 | 5.64e-14 | 1.13e-13 | 9.33e-14 | 2.45e-10 | 6.99e-15 | PASS |

| family | N=12 seconds per trajectory (201 times) |
|---|---|
| tfim | 0.28 |
| lfim | 0.28 |
| xxz | 0.29 |

OVERALL: PASS