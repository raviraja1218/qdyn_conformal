# Step 2.2 timing and projection (frozen)
CPUs: 16; RAM: 9946 MB; best workers: 8; measured speedup over 1 worker: 5.2x

```
family  lfim  tfim   xxz
N                       
8       0.08  0.08  0.07
10      0.12  0.12  0.12
12      0.34  0.33  0.57
14      2.45  1.15  1.02
16      6.09  6.01  5.62
```

Projected full generation (all 3 families, S2 as designed): serial 2.5 h, with 8 workers about 0.5 h.
Budget rule (24 h): WITHIN BUDGET, keep S2 N=16 count at 200