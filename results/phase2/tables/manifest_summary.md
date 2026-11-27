# Step 2.3 manifest summary
config sha256: 859792fa3d339e4ccaa4ea9a1ae2018a70942353f50884d12e317ad98e1e1db2

```
family   set    n  expected  N8  N10  N12  N14  N16  N18  cells  files  valid
  tfim train 2880      2880 960  960  960    0    0    0     40     12   2880
  tfim   val  720       720 240  240  240    0    0    0     40      3    720
  tfim  ccal  240       240  80   80   80    0    0    0     40      1    240
  tfim  tcal  240       240  80   80   80    0    0    0     40      1    240
  tfim  test  720       720 240  240  240    0    0    0     40      3    720
  tfim    S2  500       500   0    0    0  300  200    0     40     20    500
  tfim    S3  700       700 234  233  233    0    0    0     14      7    700
  tfim   S4a  650       650 217  217  216    0    0    0     40      7    650
  tfim   S4b  650       650 217  217  216    0    0    0     40      7    650
  tfim S2N18  100       100   0    0    0    0    0  100     37     10    100
  lfim train 2880      2880 960  960  960    0    0    0    100     12   2880
  lfim   val  720       720 240  240  240    0    0    0    100      3    720
  lfim  ccal  240       240  80   80   80    0    0    0     93      1    240
  lfim  tcal  240       240  80   80   80    0    0    0     90      1    240
  lfim  test  720       720 240  240  240    0    0    0    100      3    720
  lfim    S2  500       500   0    0    0  300  200    0     99     20    500
  lfim    S3  700       700 234  233  233    0    0    0     80      7    700
  lfim   S4a  650       650 217  217  216    0    0    0    100      7    650
  lfim   S4b  650       650 217  217  216    0    0    0    100      7    650
  lfim S2N18  100       100   0    0    0    0    0  100     61     10    100
   xxz train 2880      2880 960  960  960    0    0    0    100     12   2880
   xxz   val  720       720 240  240  240    0    0    0    100      3    720
   xxz  ccal  240       240  80   80   80    0    0    0     91      1    240
   xxz  tcal  240       240  80   80   80    0    0    0     92      1    240
   xxz  test  720       720 240  240  240    0    0    0    100      3    720
   xxz    S2  500       500   0    0    0  300  200    0    100     20    500
   xxz    S3  700       700 234  233  233    0    0    0     80      7    700
   xxz   S4a  650       650 217  217  216    0    0    0    100      7    650
   xxz   S4b  650       650 217  217  216    0    0    0    100      7    650
   xxz S2N18  100       100   0    0    0    0    0  100     65     10    100
```

Per (family, set): exact id set equals the design, N balance, single config hash with clean code, all trajectories valid:
- tfim/train: PASS
- tfim/val: PASS
- tfim/ccal: PASS
- tfim/tcal: PASS
- tfim/test: PASS
- tfim/S2: PASS
- tfim/S3: PASS
- tfim/S4a: PASS
- tfim/S4b: PASS
- tfim/S2N18: PASS
- lfim/train: PASS
- lfim/val: PASS
- lfim/ccal: PASS
- lfim/tcal: PASS
- lfim/test: PASS
- lfim/S2: PASS
- lfim/S3: PASS
- lfim/S4a: PASS
- lfim/S4b: PASS
- lfim/S2N18: PASS
- xxz/train: PASS
- xxz/val: PASS
- xxz/ccal: PASS
- xxz/tcal: PASS
- xxz/test: PASS
- xxz/S2: PASS
- xxz/S3: PASS
- xxz/S4a: PASS
- xxz/S4b: PASS
- xxz/S2N18: PASS

Total trajectories: 22200 (expected 22200)
ID test cells per family: tfim=40, lfim=100, xxz=100

OVERALL: PASS