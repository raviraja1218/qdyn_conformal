# Step 2.1 validation summary
simulator commit: 966736c  config sha256: f8eb764e57f444b7e6965e7407cb8ab0f37453f187c50fccf3502beb368b28cc

| family | n cfg | max norm err | max energy drift | max dense diff | max qutip diff | XXZ m_z range | PASS |
|---|---|---|---|---|---|---|---|
| lfim | 35 | 6.81e-14 | 1.06e-13 | 1.05e-13 | 4.22e-10 | 9.88e-01 | PASS |
| tfim | 35 | 5.80e-14 | 6.66e-14 | 6.92e-14 | 3.17e-10 | 1.11e+00 | PASS |
| xxz | 35 | 2.54e-14 | 4.07e-14 | 4.50e-14 | 1.70e-10 | 8.88e-15 | PASS |

| family | N=12 seconds per trajectory (201 times) |
|---|---|
| tfim | 0.29 |
| lfim | 0.29 |
| xxz | 0.25 |

OVERALL: PASS