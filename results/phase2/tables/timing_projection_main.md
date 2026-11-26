# Step 2.2 timing and projection (main)
CPUs: 16; RAM: 9946 MB; best workers: 8; measured speedup over 1 worker: 4.3x

```
family   lfim  tfim   xxz
N                        
8        0.07  0.11  0.08
10       0.14  0.18  0.12
12       0.36  0.37  0.30
14       2.73  2.22  1.00
16      15.15  6.14  5.49
```

Projected full generation (all 3 families, S2 as designed): serial 2.8 h, with 8 workers about 0.7 h.
Budget rule (24 h): WITHIN BUDGET, keep S2 N=16 count at 200