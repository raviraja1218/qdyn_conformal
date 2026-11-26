# Step 2.2 timing and projection (n18)
CPUs: 16; RAM: 9946 MB; best workers: 8; measured speedup over 1 worker: 4.2x

```
family   lfim   tfim    xxz
N                          
16      17.64   6.45   5.39
18      38.86  33.45  50.72
```

N=18: 100 per family would take about 0.8 h (limit 6 h = 25% of budget); peak 1077 MB per worker x 8 workers; memory safe: False
N=18 verdict: SKIP (cut order)