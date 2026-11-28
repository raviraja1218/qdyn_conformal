# Phase 3 Completion Report
## Surrogate models and accuracy baselines

**Project:** `qdyn_conformal`  
**Generated:** 2026-11-28 by `phases/phase3_models/step35_report.py` from the files under `results/phase3/`  
**Head commit before lock:** `07c4067`  
**Status:** Phase 3 complete. The accuracy bar is **missed** on 4 non-trivial (family, observable) pairs by every neural model (see R10). Per the plan, a data re-check was run and the miss is reported as a result; no model was changed after the freeze.

## 1. Summary
- Trained and froze 150 checkpoints: FNO-P, FNO-D, FNO-Q, DeepONet and GP, 10 seeds each, in TFIM, LFIM and XXZ.
- Wrote 1,650 prediction files (3 families x 5 variants x 10 seeds x 11 sets, including the pilot) and 33 label files. All are validated by `src/qdata/pred_loader.py` and hashed in the manifest.
- Accuracy bar (5% pooled relative error, FNO-P, ID test, tau <= 5): missed on 4 non-trivial pairs. The data checklist attributes the miss to the `zbits` initial states and to a generalization gap (train error about 1%, val and test about 7-10%). Not a data defect.
- Time extrapolation (S1, tau in (5, 10]) fails for all models. This is a result, not a fault.
- The GP is much weaker than the neural models. The DeepONet is slightly better than FNO-P on the failing pairs. The FNO-Q median is slightly better than FNO-P. Seed spread is in `variant_comparison.csv`; no ranking is claimed beyond what those tables show.
- Phase 4 is ready: order statistics exist (k = 217 and 229 of 240) and every family has at least 40 distinct `tcal` cells (R13).

## 2. Steps, commits and tags
| Step | Tag | Present |
|---|---|---|
| phase2-locked | `phase2-locked` | [x] |
| step3.1-design-frozen | `step3.1-design-frozen` | [x] |
| step3.1b-design-frozen | `step3.1b-design-frozen` | [x] |
| step3.2-locked | `step3.2-locked` | [x] |
| step3.3-models-frozen | `step3.3-models-frozen` | [x] |
| step3.4-design-frozen | `step3.4-design-frozen` | [x] |
| step3.4-labels-added | `step3.4-labels-added` | [x] |
| step3.4-fno-window | `step3.4-fno-window` | [x] |
| step3.4-locked | `step3.4-locked` | [x] |

Commit hashes: `git log --oneline --decorate` in the repository. Amendments: 09 (Amendment 4), 10 (4a), 11 (4b), 12 (4c), 13 (4d) in `00_admin/preregistration/`.

## 3. Results
### R1 Entry and guards
Source: `results/phase3/logs/entry_check.txt` (last 10 lines)

```
phase2-locked
LOCKS OK
torch 2.10.0+cu130 cuda True NVIDIA GeForce RTX 4050 Laptop GPU
memory.total [MiB], memory.free [MiB]
6141 MiB, 5159 MiB
/dev/sdd       1007G  145G  811G  16% /
lrwxrwxrwx 1 raviraja raviraja 47 Nov 26 14:49 data -> /home/raviraja/Research/Datasets/qdyn_conformal
........................................................................ [ 92%]
......                                                                   [100%]
78 passed in 55.33s
```

Source: `results/phase3/logs/sealed_guard_test.txt` (last 10 lines)

```
...                                                                      [100%]
3 passed in 0.02s
```

Source: `results/phase3/logs/sanity_run.txt` (last 10 lines)

```
  family  relerr_m_z  relerr_m_x  relerr_c_zz  relerr_e  final_loss    seconds  passed
0   tfim    0.040034    0.013762     0.061270  0.015096    0.001208  26.856430   False
1   lfim    0.019074    0.025860     0.014422  0.012444    0.000355  26.591718   False
2    xxz    0.012063    0.006701     0.016085  0.009495    0.000112  27.791106    True
determinism (max rel diff, limit 1e-4): {'tfim': 0.0, 'lfim': 0.0, 'xxz': 0.0} PASS
SANITY (<2% on every observable, every family): FAIL -> run data checklist before changing any model
```

_log not found: `results/phase3/logs/determinism_test.txt`_

### R2 Floors: persistence error and trivial flags on val
Source: `results/phase3/tables/floors_persistence_val.csv` (12 rows total; showing 12 of 12 after filter). Full table in the file.

```
family observable  persistence_relerr  trivial
  tfim        m_z              0.9796    False
  tfim        m_x              1.6038    False
  tfim       c_zz              2.8914    False
  tfim          e              0.0000     True
  lfim        m_z              0.8562    False
  lfim        m_x              1.5836    False
  lfim       c_zz              0.3308    False
  lfim          e              0.0000     True
   xxz        m_z              0.0000     True
   xxz        m_x              1.2288    False
   xxz       c_zz              1.2215    False
   xxz          e              0.0000     True
```

### R3 Design evidence (F3 N encoding, F4 time scheme)
Source: `results/phase3/tables/design_inner_shift.csv` (18 rows total; showing 18 of 18 after filter). Full table in the file.

```
family       test             option    err
  tfim size_inner          useN=True 0.1825
  tfim     id_val          useN=True 0.0862
  tfim size_inner         useN=False 0.1273
  tfim     id_val         useN=False 0.1151
  tfim time_inner    A_fullgrid_mask 0.6010
  tfim time_inner B_train_short_grid 0.2618
  lfim size_inner          useN=True 0.2233
  lfim     id_val          useN=True 0.1448
  lfim size_inner         useN=False 0.1555
  lfim     id_val         useN=False 0.1446
  lfim time_inner    A_fullgrid_mask 0.3964
  lfim time_inner B_train_short_grid 0.3045
   xxz size_inner          useN=True 0.1090
   xxz     id_val          useN=True 0.0501
   xxz size_inner         useN=False 0.0749
   xxz     id_val         useN=False 0.0595
   xxz time_inner    A_fullgrid_mask 0.5184
   xxz time_inner B_train_short_grid 0.1945
```

Choices: N/18 scalar input and scheme B (train on the 101-point [0, 5] grid, apply on [0, 10]); see Amendment 4a.

### R4 Tuning budget parity
Source: `results/phase3/tables/tuning_budget_parity.csv` (9 rows total; showing 9 of 9 after filter). Full table in the file.

```
family   cls  trials  epochs_per_trial  minutes                            best_cfg  best_val
  tfim   don       6             200.0  13.8704 {"depth": 4, "width": 256, "K": 64}    0.0342
  tfim fno_p       6             200.0  18.0472                  {"w": 64, "m": 12}    0.0338
  tfim    gp       6               NaN   2.1764  {'kernel': 'matern52', 'M': 12000}    0.0879
  lfim   don       6             200.0  13.7593 {"depth": 3, "width": 256, "K": 32}    0.0488
  lfim fno_p       6             200.0  17.8026                  {"w": 64, "m": 12}    0.0533
  lfim    gp       6               NaN 180.3067       {'kernel': 'rbf', 'M': 12000}    0.1301
   xxz   don       6             200.0  13.6186 {"depth": 3, "width": 384, "K": 32}    0.0327
   xxz fno_p       6             200.0  18.0714                  {"w": 64, "m": 16}    0.0337
   xxz    gp       6               NaN   1.1955  {'kernel': 'matern52', 'M': 12000}    0.0453
```

### R5 Baseline accuracy on val
Source: `results/phase3/tables/baseline_accuracy_val.csv` (36 rows total; showing 36 of 36 after filter). Full table in the file.

```
family       model observable   mean     sd  n trivial
  tfim persistence        m_z 0.9796    NaN  1   False
  tfim persistence        m_x 1.6038    NaN  1   False
  tfim persistence       c_zz 2.8914    NaN  1   False
  tfim persistence          e 0.0000    NaN  1    True
  lfim persistence        m_z 0.8562    NaN  1   False
  lfim persistence        m_x 1.5836    NaN  1   False
  lfim persistence       c_zz 0.3308    NaN  1   False
  lfim persistence          e 0.0000    NaN  1    True
   xxz persistence        m_z 0.0000    NaN  1    True
   xxz persistence        m_x 1.2288    NaN  1   False
   xxz persistence       c_zz 1.2215    NaN  1   False
   xxz persistence          e 0.0000    NaN  1    True
  tfim    deeponet        m_z 0.0277 0.0014 10     NaN
  tfim    deeponet        m_x 0.0054 0.0005 10     NaN
  tfim    deeponet       c_zz 0.0576 0.0026 10     NaN
  tfim    deeponet          e 0.0065 0.0004 10     NaN
  tfim          gp        m_z 0.1267 0.0013 10     NaN
  tfim          gp        m_x 0.0009 0.0002 10     NaN
  tfim          gp       c_zz 0.2212 0.0029 10     NaN
  tfim          gp          e 0.0001 0.0000 10     NaN
  lfim    deeponet        m_z 0.0783 0.0050 10     NaN
  lfim    deeponet        m_x 0.0648 0.0031 10     NaN
  lfim    deeponet       c_zz 0.0260 0.0032 10     NaN
  lfim    deeponet          e 0.0173 0.0038 10     NaN
  lfim          gp        m_z 0.2695 0.0038 10     NaN
  lfim          gp        m_x 0.2110 0.0019 10     NaN
  lfim          gp       c_zz 0.0463 0.0003 10     NaN
  lfim          gp          e 0.0005 0.0000 10     NaN
   xxz    deeponet        m_z 0.0098 0.0012 10     NaN
   xxz    deeponet        m_x 0.0104 0.0006 10     NaN
   xxz    deeponet       c_zz 0.0716 0.0019 10     NaN
   xxz    deeponet          e 0.0098 0.0013 10     NaN
   xxz          gp        m_z 0.0000 0.0000 10     NaN
   xxz          gp        m_x 0.0119 0.0014 10     NaN
   xxz          gp       c_zz 0.1691 0.0010 10     NaN
   xxz          gp          e 0.0003 0.0000 10     NaN
```

### R6 Training record
`results/phase3/tables/training_runs.csv`: 150 runs recorded.

```
            count        mean        std         min         25%         50%         75%         max
seed        150.0       4.500      2.882       0.000       2.000       4.500       7.000       9.000
params      120.0  485986.667  92432.473  335012.000  432836.000  434900.000  563908.000  694180.000
epochs      120.0     600.000      0.000     600.000     600.000     600.000     600.000     600.000
minutes     150.0      10.806      7.582       0.357       9.983      10.165      11.434      31.953
peak_mb     120.0     138.568     45.235      85.681     112.781     124.980     149.098     215.179
final_loss  120.0       0.000      0.000       0.000       0.000       0.000       0.001       0.001
val_mean    150.0       0.047      0.029       0.023       0.026       0.032       0.053       0.134
```

### R7 Accuracy by evaluation set (ID test shown)
Source: `results/phase3/tables/accuracy_by_set.csv` (840 rows total; showing 60 of 120 after filter). Full table in the file.

```
family variant  set window kind observable  n_traj  err_mean  err_sd  err_worst  rmse_mean  err_seedavg  persistence  trivial  frac_const  desc eval_set
  tfim   fno_p test    <=5  all        m_z     720    0.0341  0.0031     0.0403     0.0070       0.0242       1.0041    False      0.1722   NaN     test
  tfim   fno_p test    <=5  all        m_x     720    0.0031  0.0005     0.0043     0.0005       0.0013       1.6160    False      0.8722   NaN     test
  tfim   fno_p test    <=5  all       c_zz     720    0.0686  0.0063     0.0826     0.0104       0.0516       2.9688    False      0.0000   NaN     test
  tfim   fno_p test    <=5  all          e     720    0.0093  0.0005     0.0100     0.0036       0.0041       0.0000     True      1.0000   NaN     test
  tfim   fno_p test   5-10  all        m_z     720    0.3274  0.0030     0.3319     0.0666       0.3252       0.9868    False      0.1722   NaN       S1
  tfim   fno_p test   5-10  all        m_x     720    0.3828  0.0044     0.3907     0.0440       0.3818       2.7127    False      0.8722   NaN       S1
  tfim   fno_p test   5-10  all       c_zz     720    0.9307  0.0083     0.9433     0.1111       0.9268       3.6869    False      0.0000   NaN       S1
  tfim   fno_p test   5-10  all          e     720    0.0162  0.0038     0.0242     0.0064       0.0070       0.0000     True      1.0000   NaN       S1
  tfim   fno_d test    <=5  all        m_z     720    0.0355  0.0024     0.0402     0.0073       0.0269       1.0041    False      0.1722   NaN     test
  tfim   fno_d test    <=5  all        m_x     720    0.0047  0.0003     0.0052     0.0008       0.0020       1.6160    False      0.8722   NaN     test
  tfim   fno_d test    <=5  all       c_zz     720    0.0677  0.0050     0.0779     0.0103       0.0546       2.9688    False      0.0000   NaN     test
  tfim   fno_d test    <=5  all          e     720    0.0121  0.0008     0.0137     0.0048       0.0063       0.0000     True      1.0000   NaN     test
  tfim   fno_d test   5-10  all        m_z     720    0.3236  0.0028     0.3287     0.0659       0.3216       0.9868    False      0.1722   NaN       S1
  tfim   fno_d test   5-10  all        m_x     720    0.3844  0.0043     0.3913     0.0442       0.3833       2.7127    False      0.8722   NaN       S1
  tfim   fno_d test   5-10  all       c_zz     720    0.9191  0.0066     0.9303     0.1097       0.9166       3.6869    False      0.0000   NaN       S1
  tfim   fno_d test   5-10  all          e     720    0.0225  0.0058     0.0343     0.0089       0.0117       0.0000     True      1.0000   NaN       S1
  tfim   fno_q test    <=5  all        m_z     720    0.0308  0.0023     0.0347     0.0063       0.0227       1.0041    False      0.1722   NaN     test
  tfim   fno_q test    <=5  all        m_x     720    0.0012  0.0002     0.0016     0.0002       0.0005       1.6160    False      0.8722   NaN     test
  tfim   fno_q test    <=5  all       c_zz     720    0.0679  0.0035     0.0755     0.0103       0.0525       2.9688    False      0.0000   NaN     test
  tfim   fno_q test    <=5  all          e     720    0.0061  0.0004     0.0068     0.0024       0.0029       0.0000     True      1.0000   NaN     test
  tfim   fno_q test   5-10  all        m_z     720    0.3335  0.0093     0.3503     0.0679       0.3280       0.9868    False      0.1722   NaN       S1
  tfim   fno_q test   5-10  all        m_x     720    0.3940  0.0166     0.4233     0.0453       0.3893       2.7127    False      0.8722   NaN       S1
  tfim   fno_q test   5-10  all       c_zz     720    0.9343  0.0165     0.9621     0.1116       0.9228       3.6869    False      0.0000   NaN       S1
  tfim   fno_q test   5-10  all          e     720    0.0225  0.0132     0.0576     0.0089       0.0136       0.0000     True      1.0000   NaN       S1
  tfim     don test    <=5  all        m_z     720    0.0301  0.0012     0.0319     0.0062       0.0201       1.0041    False      0.1722   NaN     test
  tfim     don test    <=5  all        m_x     720    0.0063  0.0008     0.0075     0.0010       0.0024       1.6160    False      0.8722   NaN     test
  tfim     don test    <=5  all       c_zz     720    0.0592  0.0026     0.0623     0.0090       0.0423       2.9688    False      0.0000   NaN     test
  tfim     don test    <=5  all          e     720    0.0072  0.0005     0.0082     0.0029       0.0034       0.0000     True      1.0000   NaN     test
  tfim     don test   5-10  all        m_z     720    0.3145  0.0189     0.3504     0.0640       0.3069       0.9868    False      0.1722   NaN       S1
  tfim     don test   5-10  all        m_x     720    0.7820  0.1071     0.9592     0.0900       0.7702       2.7127    False      0.8722   NaN       S1
  tfim     don test   5-10  all       c_zz     720    0.9908  0.0970     1.1951     0.1183       0.9631       3.6869    False      0.0000   NaN       S1
  tfim     don test   5-10  all          e     720    0.0082  0.0007     0.0096     0.0032       0.0036       0.0000     True      1.0000   NaN       S1
  tfim      gp test    <=5  all        m_z     720    0.1228  0.0012     0.1245     0.0252       0.1193       1.0041    False      0.1722   NaN     test
  tfim      gp test    <=5  all        m_x     720    0.0009  0.0001     0.0011     0.0002       0.0007       1.6160    False      0.8722   NaN     test
  tfim      gp test    <=5  all       c_zz     720    0.2263  0.0022     0.2299     0.0344       0.2110       2.9688    False      0.0000   NaN     test
  tfim      gp test    <=5  all          e     720    0.0001  0.0000     0.0001     0.0000       0.0001       0.0000     True      1.0000   NaN     test
  tfim      gp test   5-10  all        m_z     720    0.7759  0.0373     0.8538     0.1580       0.7529       0.9868    False      0.1722   NaN       S1
  tfim      gp test   5-10  all        m_x     720    0.6976  0.0098     0.7233     0.0803       0.6949       2.7127    False      0.8722   NaN       S1
  tfim      gp test   5-10  all       c_zz     720    0.9801  0.0436     1.0877     0.1170       0.9558       3.6869    False      0.0000   NaN       S1
  tfim      gp test   5-10  all          e     720    0.0004  0.0000     0.0004     0.0002       0.0004       0.0000     True      1.0000   NaN       S1
  lfim   fno_p test    <=5  all        m_z     720    0.0905  0.0110     0.1180     0.0160       0.0740       0.9232    False      0.0000   NaN     test
  lfim   fno_p test    <=5  all        m_x     720    0.0653  0.0023     0.0712     0.0135       0.0496       1.4853    False      0.0000   NaN     test
  lfim   fno_p test    <=5  all       c_zz     720    0.0258  0.0037     0.0343     0.0112       0.0206       0.3299    False      0.0000   NaN     test
  lfim   fno_p test    <=5  all          e     720    0.0171  0.0044     0.0285     0.0081       0.0130       0.0000     True      1.0000   NaN     test
  lfim   fno_p test   5-10  all        m_z     720    0.6193  0.0101     0.6417     0.0923       0.6079       1.2509    False      0.0000   NaN       S1
  lfim   fno_p test   5-10  all        m_x     720    0.4104  0.0064     0.4219     0.0771       0.4033       1.6252    False      0.0000   NaN       S1
  lfim   fno_p test   5-10  all       c_zz     720    0.0631  0.0017     0.0663     0.0274       0.0589       0.3336    False      0.0000   NaN       S1
  lfim   fno_p test   5-10  all          e     720    0.0234  0.0034     0.0321     0.0110       0.0157       0.0000     True      1.0000   NaN       S1
  lfim   fno_d test    <=5  all        m_z     720    0.0838  0.0043     0.0929     0.0148       0.0705       0.9232    False      0.0000   NaN     test
  lfim   fno_d test    <=5  all        m_x     720    0.0626  0.0034     0.0676     0.0130       0.0510       1.4853    False      0.0000   NaN     test
  lfim   fno_d test    <=5  all       c_zz     720    0.0268  0.0021     0.0301     0.0116       0.0216       0.3299    False      0.0000   NaN     test
  lfim   fno_d test    <=5  all          e     720    0.0191  0.0018     0.0221     0.0090       0.0137       0.0000     True      1.0000   NaN     test
  lfim   fno_d test   5-10  all        m_z     720    0.6097  0.0080     0.6259     0.0909       0.6032       1.2509    False      0.0000   NaN       S1
  lfim   fno_d test   5-10  all        m_x     720    0.3998  0.0044     0.4084     0.0751       0.3964       1.6252    False      0.0000   NaN       S1
  lfim   fno_d test   5-10  all       c_zz     720    0.0628  0.0027     0.0689     0.0273       0.0590       0.3336    False      0.0000   NaN       S1
  lfim   fno_d test   5-10  all          e     720    0.0274  0.0051     0.0388     0.0129       0.0200       0.0000     True      1.0000   NaN       S1
  lfim   fno_q test    <=5  all        m_z     720    0.0910  0.0179     0.1289     0.0161       0.0727       0.9232    False      0.0000   NaN     test
  lfim   fno_q test    <=5  all        m_x     720    0.0607  0.0043     0.0684     0.0126       0.0464       1.4853    False      0.0000   NaN     test
  lfim   fno_q test    <=5  all       c_zz     720    0.0236  0.0059     0.0366     0.0103       0.0188       0.3299    False      0.0000   NaN     test
  lfim   fno_q test    <=5  all          e     720    0.0151  0.0048     0.0245     0.0071       0.0119       0.0000     True      1.0000   NaN     test
```

### R8 Per initial-state kind
Source: `results/phase3/tables/accuracy_by_init_kind.csv` (1800 rows total; showing 40 of 1800 after filter). Full table in the file.

```
family variant    set window  kind observable  n_traj  err_mean  err_sd  err_worst  rmse_mean  err_seedavg  persistence  trivial  frac_const  desc
  tfim   fno_p   test    <=5 zbits        m_z     520    0.0509  0.0046     0.0600     0.0082       0.0361       1.0090    False      0.0308   NaN
  tfim   fno_p   test    <=5 zbits        m_x     520       NaN     NaN        NaN     0.0006          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test    <=5 zbits       c_zz     520    0.1172  0.0107     0.1410     0.0123       0.0882       2.9599    False      0.0000   NaN
  tfim   fno_p   test    <=5 zbits          e     520    0.0160  0.0008     0.0173     0.0043       0.0071       0.0000     True      1.0000   NaN
  tfim   fno_p   test    <=5  plus        m_z      92    0.0012  0.0001     0.0014     0.0005       0.0008       1.0000    False      0.0000   NaN
  tfim   fno_p   test    <=5  plus        m_x      92    0.0009  0.0000     0.0009     0.0004       0.0005       1.6160    False      0.0000   NaN
  tfim   fno_p   test    <=5  plus       c_zz      92    0.0022  0.0001     0.0023     0.0004       0.0015       1.0000    False      0.0000   NaN
  tfim   fno_p   test    <=5  plus          e      92    0.0008  0.0000     0.0009     0.0007       0.0004       0.0000     True      1.0000   NaN
  tfim   fno_p   test    <=5  neel        m_z     108       NaN     NaN        NaN     0.0005          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test    <=5  neel        m_x     108       NaN     NaN        NaN     0.0002          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test    <=5  neel       c_zz     108    0.0019  0.0001     0.0022     0.0005       0.0012       3.5213    False      0.0000   NaN
  tfim   fno_p   test    <=5  neel          e     108       NaN     NaN        NaN     0.0006          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test   5-10 zbits        m_z     520    0.3437  0.0040     0.3472     0.0562       0.3397       0.9715    False      0.0308   NaN
  tfim   fno_p   test   5-10 zbits        m_x     520       NaN     NaN        NaN     0.0007          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test   5-10 zbits       c_zz     520    1.0449  0.0100     1.0604     0.0728       1.0322       4.3627    False      0.0000   NaN
  tfim   fno_p   test   5-10 zbits          e     520    0.0255  0.0061     0.0370     0.0068       0.0109       0.0000     True      1.0000   NaN
  tfim   fno_p   test   5-10  plus        m_z      92    0.3123  0.0036     0.3181     0.1301       0.3121       1.0000    False      0.0000   NaN
  tfim   fno_p   test   5-10  plus        m_x      92    0.3827  0.0044     0.3906     0.1232       0.3817       2.7127    False      0.0000   NaN
  tfim   fno_p   test   5-10  plus       c_zz      92    0.7915  0.0103     0.8061     0.1582       0.7908       1.0000    False      0.0000   NaN
  tfim   fno_p   test   5-10  plus          e      92    0.0065  0.0020     0.0096     0.0058       0.0037       0.0000     True      1.0000   NaN
  tfim   fno_p   test   5-10  neel        m_z     108       NaN     NaN        NaN     0.0035          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test   5-10  neel        m_x     108       NaN     NaN        NaN     0.0004          NaN          NaN     True      1.0000   NaN
  tfim   fno_p   test   5-10  neel       c_zz     108    0.9710  0.0077     0.9813     0.1885       0.9705       4.6473    False      0.0000   NaN
  tfim   fno_p   test   5-10  neel          e     108       NaN     NaN        NaN     0.0039          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5 zbits        m_z     210    0.1223  0.0083     0.1333     0.0184       0.0904       0.9082    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5 zbits        m_x     210       NaN     NaN        NaN     0.0010          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5 zbits       c_zz     210    0.2701  0.0108     0.2848     0.0257       0.1929       2.9744    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5 zbits          e     210    0.0609  0.0066     0.0703     0.0153       0.0446       0.0000     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5  plus        m_z      53    0.0206  0.0025     0.0238     0.0087       0.0165       1.0000    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5  plus        m_x      53    0.0225  0.0040     0.0287     0.0111       0.0165       1.4563    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5  plus       c_zz      53    0.0617  0.0105     0.0850     0.0114       0.0539       1.0000    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5  plus          e      53    0.0160  0.0043     0.0242     0.0149       0.0150       0.0000     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5  neel        m_z      37       NaN     NaN        NaN     0.0066          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5  neel        m_x      37       NaN     NaN        NaN     0.0010          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14    <=5  neel       c_zz      37    0.0719  0.0127     0.0970     0.0187       0.0626       3.5423    False      0.0000   NaN
  tfim   fno_p S2_N14    <=5  neel          e      37       NaN     NaN        NaN     0.0067          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14   5-10 zbits        m_z     210    0.2478  0.0057     0.2566     0.0372       0.2327       0.8899    False      0.0000   NaN
  tfim   fno_p S2_N14   5-10 zbits        m_x     210       NaN     NaN        NaN     0.0008          NaN          NaN     True      1.0000   NaN
  tfim   fno_p S2_N14   5-10 zbits       c_zz     210    0.7823  0.0240     0.8157     0.0411       0.7196       5.6585    False      0.0000   NaN
  tfim   fno_p S2_N14   5-10 zbits          e     210    0.0614  0.0058     0.0659     0.0154       0.0456       0.0000     True      1.0000   NaN
```

### R9 Shift-axis detail
Source: `results/phase3/tables/accuracy_shift_axes.csv` (9980 rows total; showing 40 of 9980 after filter). Full table in the file.

```
family variant          set window kind observable  n_traj  err_mean  err_sd  err_worst  rmse_mean  err_seedavg  persistence trivial  frac_const                                                desc      axis  tau
  tfim   fno_p       testN8    <=5  all        m_z   240.0    0.0249  0.0026     0.0295     0.0053       0.0172       0.9945   False      0.1875                                                 NaN         N  NaN
  tfim   fno_p       testN8    <=5  all        m_x   240.0    0.0038  0.0004     0.0044     0.0006       0.0014       1.6081   False      0.8917                                                 NaN         N  NaN
  tfim   fno_p       testN8    <=5  all       c_zz   240.0    0.0568  0.0063     0.0710     0.0091       0.0457       2.9138   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p       testN8    <=5  all          e   240.0    0.0082  0.0005     0.0089     0.0032       0.0039       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p       testN8   5-10  all        m_z   240.0    0.3738  0.0055     0.3796     0.0789       0.3718       1.0007   False      0.1875                                                 NaN         N  NaN
  tfim   fno_p       testN8   5-10  all        m_x   240.0    0.6361  0.0095     0.6532     0.0709       0.6353       2.7335   False      0.8917                                                 NaN         N  NaN
  tfim   fno_p       testN8   5-10  all       c_zz   240.0    0.9412  0.0117     0.9576     0.1319       0.9379       3.1849   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p       testN8   5-10  all          e   240.0    0.0183  0.0050     0.0299     0.0070       0.0081       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p      testN10    <=5  all        m_z   240.0    0.0328  0.0032     0.0386     0.0065       0.0233       1.0284   False      0.1917                                                 NaN         N  NaN
  tfim   fno_p      testN10    <=5  all        m_x   240.0    0.0027  0.0002     0.0031     0.0004       0.0010       1.7382   False      0.8750                                                 NaN         N  NaN
  tfim   fno_p      testN10    <=5  all       c_zz   240.0    0.0607  0.0048     0.0707     0.0095       0.0453       3.0704   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p      testN10    <=5  all          e   240.0    0.0087  0.0006     0.0096     0.0033       0.0033       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p      testN10   5-10  all        m_z   240.0    0.3151  0.0026     0.3195     0.0620       0.3130       1.0006   False      0.1917                                                 NaN         N  NaN
  tfim   fno_p      testN10   5-10  all        m_x   240.0    0.2253  0.0086     0.2376     0.0237       0.2237       2.9660   False      0.8750                                                 NaN         N  NaN
  tfim   fno_p      testN10   5-10  all       c_zz   240.0    0.9463  0.0062     0.9552     0.1108       0.9429       3.9972   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p      testN10   5-10  all          e   240.0    0.0155  0.0038     0.0229     0.0059       0.0060       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p      testN12    <=5  all        m_z   240.0    0.0427  0.0039     0.0504     0.0088       0.0306       0.9911   False      0.1375                                                 NaN         N  NaN
  tfim   fno_p      testN12    <=5  all        m_x   240.0    0.0028  0.0009     0.0051     0.0005       0.0013       1.5300   False      0.8500                                                 NaN         N  NaN
  tfim   fno_p      testN12    <=5  all       c_zz   240.0    0.0898  0.0085     0.1078     0.0123       0.0651       2.9083   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p      testN12    <=5  all          e   240.0    0.0104  0.0006     0.0112     0.0043       0.0049       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p      testN12   5-10  all        m_z   240.0    0.2815  0.0017     0.2843     0.0570       0.2789       0.9581   False      0.1375                                                 NaN         N  NaN
  tfim   fno_p      testN12   5-10  all        m_x   240.0    0.1198  0.0040     0.1251     0.0153       0.1172       2.5073   False      0.8500                                                 NaN         N  NaN
  tfim   fno_p      testN12   5-10  all       c_zz   240.0    0.8843  0.0077     0.8963     0.0858       0.8785       4.1618   False      0.0000                                                 NaN         N  NaN
  tfim   fno_p      testN12   5-10  all          e   240.0    0.0148  0.0028     0.0194     0.0061       0.0069       0.0000    True      1.0000                                                 NaN         N  NaN
  tfim   fno_p   S3_region0    <=5  all        m_z   700.0    0.1217  0.0077     0.1343     0.0292       0.1069       0.5797   False      0.1786                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0    <=5  all        m_x   700.0    0.1249  0.0098     0.1382     0.0129       0.1174       3.6074   False      0.8629                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0    <=5  all       c_zz   700.0    0.2227  0.0083     0.2409     0.0366       0.1918       2.5569   False      0.0000                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0    <=5  all          e   700.0    0.0476  0.0038     0.0521     0.0236       0.0380       0.0000    True      1.0000                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0   5-10  all        m_z   700.0    0.2235  0.0050     0.2314     0.0538       0.2133       0.5882   False      0.1786                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0   5-10  all        m_x   700.0    1.0520  0.0150     1.0800     0.0603       1.0493       6.5664   False      0.8629                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0   5-10  all       c_zz   700.0    0.7734  0.0083     0.7878     0.1083       0.7603       2.8620   False      0.0000                                                 NaN S3_region  NaN
  tfim   fno_p   S3_region0   5-10  all          e   700.0    0.0533  0.0054     0.0589     0.0265       0.0408       0.0000    True      1.0000                                                 NaN S3_region  NaN
  tfim   fno_p S3_margin_b0    <=5  all        m_z   140.0    0.0417  0.0029     0.0459     0.0094       0.0327       0.6861   False      0.2000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0    <=5  all        m_x   140.0    0.0164  0.0018     0.0204     0.0018       0.0137       3.5402   False      0.8500 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0    <=5  all       c_zz   140.0    0.0996  0.0063     0.1150     0.0163       0.0791       2.7824   False      0.0000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0    <=5  all          e   140.0    0.0159  0.0012     0.0181     0.0074       0.0100       0.0000    True      1.0000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0   5-10  all        m_z   140.0    0.2360  0.0019     0.2381     0.0534       0.2334       0.6954   False      0.2000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0   5-10  all        m_x   140.0    1.0889  0.0097     1.1106     0.0451       1.0883       9.2237   False      0.8500 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0   5-10  all       c_zz   140.0    0.8143  0.0049     0.8202     0.1117       0.8097       3.1640   False      0.0000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
  tfim   fno_p S3_margin_b0   5-10  all          e   140.0    0.0211  0.0043     0.0300     0.0098       0.0109       0.0000    True      1.0000 margin 0.0006 to 0.0500 (from observed train range) S3_margin  NaN
```

### R10 Accuracy bar decision (FNO-P)
Source: `results/phase3/tables/accuracy_bar_decision.csv` (12 rows total; showing 12 of 12 after filter). Full table in the file.

```
family observable  fno_p_mean  fno_p_sd  fno_p_worst  ci95_lo  ci95_hi  persistence  trivial  below_5pct
  tfim        m_z      0.0341    0.0031       0.0403   0.0295   0.0393       1.0041    False        True
  tfim        m_x      0.0031    0.0005       0.0043   0.0026   0.0037       1.6160    False        True
  tfim       c_zz      0.0686    0.0063       0.0826   0.0612   0.0767       2.9688    False       False
  tfim          e      0.0093    0.0005       0.0100   0.0084   0.0103       0.0000     True        True
  lfim        m_z      0.0905    0.0110       0.1180   0.0773   0.1044       0.9232    False       False
  lfim        m_x      0.0653    0.0023       0.0712   0.0600   0.0708       1.4853    False       False
  lfim       c_zz      0.0258    0.0037       0.0343   0.0198   0.0335       0.3299    False        True
  lfim          e      0.0171    0.0044       0.0285   0.0117   0.0229       0.0000     True        True
   xxz        m_z      0.0146    0.0024       0.0199   0.0130   0.0162       0.0000     True        True
   xxz        m_x      0.0078    0.0008       0.0095   0.0054   0.0102       1.2699    False        True
   xxz       c_zz      0.0850    0.0043       0.0916   0.0775   0.0929       1.2209    False       False
   xxz          e      0.0159    0.0031       0.0217   0.0123   0.0206       0.0000     True        True
```

Data checklist outcome (7 points):

Source: `results/phase3/logs/data_checklist.txt` (last 40 lines)

```
    PASS

[4] STRATA: FNO-P error on test (tau<=5) by initial-state kind, failing pairs
    tfim  c_zz  {'zbits': (np.float64(0.117), 'const', np.float64(0.0)), 'plus': (np.float64(0.002), 'const', np.float64(0.0)), 'neel': (np.float64(0.002), 'const', np.float64(0.0))}
    lfim  m_z   {'zbits': (np.float64(0.097), 'const', np.float64(0.0)), 'plus': (np.float64(0.01), 'const', np.float64(0.0)), 'neel': (np.float64(0.028), 'const', np.float64(0.0))}
    lfim  m_x   {'zbits': (np.float64(0.136), 'const', np.float64(0.0)), 'plus': (np.float64(0.005), 'const', np.float64(0.0)), 'neel': (np.float64(0.004), 'const', np.float64(0.0))}
    xxz   c_zz  {'zbits': (np.float64(0.128), 'const', np.float64(0.0)), 'plus': (np.float64(0.016), 'const', np.float64(0.0)), 'neel': (np.float64(0.004), 'const', np.float64(0.0))}
    NOTE one kind dominates

[5] PERSISTENCE recomputed independently on test (tau<=5)
    max abs difference to stored persistence: 1.1e-16 -> PASS

[6] PREDICTIONS FINITE AND INSIDE PLAUSIBLE RANGE
    non-finite values over all prediction files: 0
    max fraction outside physical bounds by variant: {'don': 0.0018, 'fno_d': 0.0015, 'fno_p': 0.0024, 'fno_q': 0.0032, 'gp': 0.0014}
    PASS

[7] UNDER OR OVERFIT: FNO-P error on train vs val vs test (tau<=5), failing pairs marked *
       pair  train    val   test
   tfim m_z 0.0089 0.0312 0.0341
   tfim m_x 0.0023 0.0026 0.0031
tfim c_zz * 0.0098 0.0655 0.0686
     tfim e 0.0046 0.0083 0.0093
 lfim m_z * 0.0089 0.0990 0.0905
 lfim m_x * 0.0094 0.0724 0.0653
  lfim c_zz 0.0064 0.0345 0.0258
     lfim e 0.0051 0.0288 0.0171
    xxz m_z 0.0047 0.0153 0.0146
    xxz m_x 0.0034 0.0081 0.0078
 xxz c_zz * 0.0108 0.0854 0.0850
      xxz e 0.0048 0.0142 0.0159
    failing pairs: val/train = 8.38, test/val = 0.96 -> overfitting gap

[extra] FNO-P and DeepONet error against tau (test) on the failing pairs
    tfim c_zz: {0.0: (np.float64(0.019), np.float64(0.014)), 1.0: (np.float64(0.079), np.float64(0.062)), 2.0: (np.float64(0.117), np.float64(0.104)), 3.0: (np.float64(0.111), np.float64(0.097)), 4.0: (np.float64(0.121), np.float64(0.105)), 5.0: (np.float64(0.164), np.float64(0.159))}
    lfim m_z: {0.0: (np.float64(0.035), np.float64(0.02)), 1.0: (np.float64(0.038), np.float64(0.023)), 2.0: (np.float64(0.07), np.float64(0.048)), 3.0: (np.float64(0.11), np.float64(0.085)), 4.0: (np.float64(0.137), np.float64(0.12)), 5.0: (np.float64(0.171), np.float64(0.159))}
    lfim m_x: {0.0: (np.float64(0.015), np.float64(0.01)), 1.0: (np.float64(0.048), np.float64(0.035)), 2.0: (np.float64(0.072), np.float64(0.058)), 3.0: (np.float64(0.067), np.float64(0.059)), 4.0: (np.float64(0.091), np.float64(0.081)), 5.0: (np.float64(0.095), np.float64(0.098))}
    xxz c_zz: {0.0: (np.float64(0.025), np.float64(0.015)), 1.0: (np.float64(0.091), np.float64(0.06)), 2.0: (np.float64(0.078), np.float64(0.062)), 3.0: (np.float64(0.084), np.float64(0.072)), 4.0: (np.float64(0.094), np.float64(0.088)), 5.0: (np.float64(0.104), np.float64(0.104))}

CHECKLIST SUMMARY: {1: True, 2: True, 3: True, 4: 'NOTE one kind dominates', 5: np.True_, 6: True, 7: 'failing pairs: val/train = 8.38, test/val = 0.96 -> overfitting gap'}
```

### R11 Variant comparison
Source: `results/phase3/tables/variant_comparison.csv` (164 rows total; showing 50 of 164 after filter). Full table in the file.

```
family eval_set window observable    don  fno_d  fno_p  fno_q     gp  fno_p_over_fno_p  fno_d_over_fno_p  fno_q_over_fno_p  don_over_fno_p  gp_over_fno_p
  lfim       S1   5-10       c_zz 0.0750 0.0628 0.0631 0.1215 0.8087               1.0            0.9947            1.9239          1.1875        12.8079
  lfim       S1   5-10          e 0.0143 0.0274 0.0234 0.1145 0.0003               1.0            1.1696            4.8874          0.6107         0.0130
  lfim       S1   5-10        m_x 0.3896 0.3998 0.4104 0.4564 0.9207               1.0            0.9744            1.1123          0.9495         2.2437
  lfim       S1   5-10        m_z 0.5274 0.6097 0.6193 0.6619 0.7784               1.0            0.9845            1.0688          0.8516         1.2570
  lfim   S2_N14   5-10       c_zz 0.0769 0.0681 0.0622 0.1212 0.8072               1.0            1.0943            1.9472          1.2362        12.9747
  lfim   S2_N14   5-10          e 0.0426 0.0529 0.0417 0.1228 0.0038               1.0            1.2703            2.9472          1.0225         0.0915
  lfim   S2_N14   5-10        m_x 0.3553 0.3396 0.3583 0.4055 0.9190               1.0            0.9478            1.1319          0.9916         2.5650
  lfim   S2_N14   5-10        m_z 0.4950 0.5412 0.5524 0.6111 0.7653               1.0            0.9798            1.1063          0.8961         1.3854
  lfim   S2_N14    <=5       c_zz 0.0459 0.0491 0.0423 0.0368 0.0450               1.0            1.1603            0.8685          1.0850         1.0641
  lfim   S2_N14    <=5          e 0.0414 0.0447 0.0368 0.0304 0.0037               1.0            1.2149            0.8260          1.1254         0.1001
  lfim   S2_N14    <=5        m_x 0.1093 0.1146 0.1131 0.1045 0.2058               1.0            1.0132            0.9238          0.9663         1.8188
  lfim   S2_N14    <=5        m_z 0.1497 0.1606 0.1490 0.1501 0.2559               1.0            1.0781            1.0075          1.0048         1.7176
  lfim   S2_N16   5-10       c_zz 0.1023 0.0947 0.0874 0.1452 0.8178               1.0            1.0830            1.6610          1.1700         9.3527
  lfim   S2_N16   5-10          e 0.0801 0.0861 0.0769 0.1483 0.0127               1.0            1.1195            1.9288          1.0419         0.1646
  lfim   S2_N16   5-10        m_x 0.3937 0.3740 0.3989 0.4361 0.9184               1.0            0.9378            1.0934          0.9871         2.3027
  lfim   S2_N16   5-10        m_z 0.4717 0.5259 0.5368 0.5783 0.7493               1.0            0.9796            1.0772          0.8787         1.3958
  lfim   S2_N16    <=5       c_zz 0.0830 0.0793 0.0713 0.0649 0.0451               1.0            1.1113            0.9095          1.1639         0.6326
  lfim   S2_N16    <=5          e 0.0789 0.0783 0.0714 0.0642 0.0125               1.0            1.0965            0.8988          1.1054         0.1754
  lfim   S2_N16    <=5        m_x 0.1402 0.1354 0.1429 0.1294 0.1807               1.0            0.9481            0.9059          0.9811         1.2651
  lfim   S2_N16    <=5        m_z 0.1820 0.2011 0.1975 0.1846 0.2628               1.0            1.0185            0.9350          0.9217         1.3307
  lfim   S2_N18   5-10       c_zz 0.1380 0.1252 0.1228 0.1924 0.8008               1.0            1.0195            1.5670          1.1239         6.5228
  lfim   S2_N18   5-10          e 0.1261 0.1232 0.1170 0.1999 0.0280               1.0            1.0528            1.7080          1.0779         0.2394
  lfim   S2_N18   5-10        m_x 0.3499 0.3021 0.3230 0.3965 0.9186               1.0            0.9352            1.2275          1.0831         2.8437
  lfim   S2_N18   5-10        m_z 0.7326 0.6778 0.7340 0.7706 0.9056               1.0            0.9235            1.0499          0.9981         1.2338
  lfim   S2_N18    <=5       c_zz 0.1292 0.1172 0.1107 0.1120 0.0483               1.0            1.0587            1.0114          1.1665         0.4360
  lfim   S2_N18    <=5          e 0.1251 0.1171 0.1116 0.1131 0.0279               1.0            1.0489            1.0133          1.1206         0.2497
  lfim   S2_N18    <=5        m_x 0.1972 0.1884 0.1968 0.1903 0.1869               1.0            0.9571            0.9671          1.0018         0.9496
  lfim   S2_N18    <=5        m_z 0.3047 0.3205 0.3330 0.3041 0.3666               1.0            0.9624            0.9133          0.9149         1.1010
  lfim       S3   5-10       c_zz 0.1384 0.1192 0.1263 0.1751 0.8317               1.0            0.9432            1.3862          1.0957         6.5831
  lfim       S3   5-10          e 0.0265 0.0505 0.0458 0.1224 0.0009               1.0            1.1025            2.6741          0.5797         0.0204
  lfim       S3   5-10        m_x 0.4279 0.4737 0.4917 0.5101 0.9272               1.0            0.9635            1.0374          0.8703         1.8859
  lfim       S3   5-10        m_z 0.5025 0.4975 0.5096 0.5370 0.8486               1.0            0.9763            1.0539          0.9861         1.6652
  lfim       S3    <=5       c_zz 0.0527 0.0631 0.0595 0.0559 0.0848               1.0            1.0601            0.9391          0.8849         1.4243
  lfim       S3    <=5          e 0.0249 0.0446 0.0407 0.0350 0.0009               1.0            1.0943            0.8586          0.6122         0.0211
  lfim       S3    <=5        m_x 0.1245 0.1186 0.1248 0.1204 0.2449               1.0            0.9499            0.9644          0.9975         1.9614
  lfim       S3    <=5        m_z 0.1412 0.1508 0.1616 0.1602 0.3111               1.0            0.9333            0.9910          0.8737         1.9248
  lfim      S4a   5-10       c_zz 1.4570 0.9823 1.1791 1.1551 1.3262               1.0            0.8331            0.9797          1.2357         1.1248
  lfim      S4a   5-10          e 1.1231 0.7574 0.9312 1.0388 1.1828               1.0            0.8133            1.1155          1.2060         1.2702
  lfim      S4a   5-10        m_x 0.7986 0.8806 0.9174 1.1063 0.9995               1.0            0.9599            1.2060          0.8706         1.0895
  lfim      S4a   5-10        m_z 0.7405 0.7212 0.8414 0.9469 1.0006               1.0            0.8572            1.1254          0.8800         1.1892
  lfim      S4a    <=5       c_zz 1.4429 1.0118 1.1793 1.1038 1.3087               1.0            0.8580            0.9360          1.2236         1.1098
  lfim      S4a    <=5          e 1.1259 0.7749 0.9434 0.9214 1.1828               1.0            0.8213            0.9767          1.1934         1.2538
  lfim      S4a    <=5        m_x 0.8997 0.9050 0.9254 0.9549 0.9996               1.0            0.9780            1.0319          0.9722         1.0801
  lfim      S4a    <=5        m_z 0.6366 0.6150 0.6639 0.7450 1.0008               1.0            0.9264            1.1222          0.9589         1.5074
  lfim      S4b   5-10       c_zz 0.1037 0.1615 0.1631 0.0803 0.9374               1.0            0.9902            0.4925          0.6358         5.7484
  lfim      S4b   5-10          e 0.0836 0.1348 0.1249 0.0517 0.0007               1.0            1.0796            0.4138          0.6692         0.0055
  lfim      S4b   5-10        m_x 0.3110 0.2879 0.3231 0.3008 0.9372               1.0            0.8911            0.9311          0.9625         2.9008
  lfim      S4b   5-10        m_z 0.6064 0.4923 0.5115 0.4967 0.7355               1.0            0.9624            0.9710          1.1855         1.4378
  lfim      S4b    <=5       c_zz 0.0995 0.1615 0.1643 0.0754 0.0336               1.0            0.9831            0.4591          0.6058         0.2047
  lfim      S4b    <=5          e 0.0820 0.1304 0.1255 0.0564 0.0006               1.0            1.0393            0.4493          0.6531         0.0048
```

### R12 Predictions store
Files in manifest: 1650 (expected 1650). Per family: {'lfim': 550, 'tfim': 550, 'xxz': 550}. Per variant: {'don': 330, 'fno_d': 330, 'fno_p': 330, 'fno_q': 330, 'gp': 330}. Pilot files: 150. Distinct commits stamped: 2.

Source: `results/phase3/logs/pred_validation.txt` (last 8 lines)

```
tfim validated
lfim validated
xxz validated
prediction files validated and hashed: 1650 (expect 1650) | failures: 0 | label files: 33 | total GB: 12.91
per family: {'lfim': 550, 'tfim': 550, 'xxz': 550} | per variant: {'don': 330, 'fno_d': 330, 'fno_p': 330, 'fno_q': 330, 'gp': 330} | pilot files: 150
distinct commits stamped: 2 | files with window pass (FNO): 990 of 990 | GP seed-0 std files: 30
MANIFEST PASS
```

### R13 Phase 4 readiness
Source: `results/phase3/tables/phase4_readiness.csv` (9 rows total; showing 9 of 9 after filter). Full table in the file.

```
family horizon_obs  n_ccal  n_tcal  k_alpha010  k_alpha005  order_stats_ok  n_cells_tcal  tolerance  fail_traj_mean  fail_traj_min  fail_traj_max  fail_groups_mean  fail_groups_min  enough_groups_ge30  has_failure_group
  tfim         m_z     240     240         217         229            True            40       0.02            59.2             48             82              27.7               25                True               True
  tfim         m_z     240     240         217         229            True            40       0.05             2.9              0              5               2.7                0                True              False
  tfim         m_z     240     240         217         229            True            40       0.10             0.2              0              1               0.2                0                True              False
  lfim         m_z     240     240         217         229            True            90       0.02           109.8            100            121              61.4               57                True               True
  lfim         m_z     240     240         217         229            True            90       0.05            25.5             20             30              20.7               16                True               True
  lfim         m_z     240     240         217         229            True            90       0.10             0.7              0              2               0.7                0                True              False
   xxz        c_zz     240     240         217         229            True            92       0.02           160.8            157            164              81.2               80                True               True
   xxz        c_zz     240     240         217         229            True            92       0.05            82.3             69             87              59.5               55                True               True
   xxz        c_zz     240     240         217         229            True            92       0.10             7.8              5             12               6.8                4                True               True
```

Pilot split-conformal dry run:

Source: `results/phase3/logs/phase4_readiness.txt` (last 9 lines)

```

PHASE 4 DRY RUN on pilot predictions (FNO-P seed 0, split-conformal on the pilot ccal rows, max abs error over tau<=5)
  tfim  alpha=0.1: pilot ccal n=20, order statistic k=19 exists=True, threshold=0.0308, coverage on pilot tcal (n=20) = 0.950
  tfim  alpha=0.05: pilot ccal n=20, order statistic k=20 exists=True, threshold=0.0554, coverage on pilot tcal (n=20) = 1.000
  lfim  alpha=0.1: pilot ccal n=20, order statistic k=19 exists=True, threshold=0.0350, coverage on pilot tcal (n=20) = 0.650
  lfim  alpha=0.05: pilot ccal n=20, order statistic k=20 exists=True, threshold=0.0414, coverage on pilot tcal (n=20) = 0.800
  xxz   alpha=0.1: pilot ccal n=20, order statistic k=19 exists=True, threshold=0.0671, coverage on pilot tcal (n=20) = 0.700
  xxz   alpha=0.05: pilot ccal n=20, order statistic k=20 exists=True, threshold=0.0682, coverage on pilot tcal (n=20) = 0.700
DRY RUN OK: ids align, labels padded with NaN beyond tau=5 are not touched, quantile computed
```

### R14 Figures
- `results/phase3/figures/fig_learning_curves.png` / `.pdf` [x]
- `results/phase3/figures/fig_predicted_vs_exact.png` / `.pdf` [x]
- `results/phase3/figures/fig_error_vs_time.png` / `.pdf` [x]
- `results/phase3/figures/fig_error_vs_N.png` / `.pdf` [x]
- `results/phase3/figures/fig_error_vs_S3_margin.png` / `.pdf` [x]
- `results/phase3/figures/fig_bar_decision.png` / `.pdf` [x]

### R15 Problems and deviations after Amendment 4
| Amendment | What changed and why |
|---|---|
| 4a | Chain encoder over per-site fields (size-agnostic); final epochs 600; 6 tuning trials at 200 epochs (the plan allowed cutting trials when the projection exceeded 16 h). |
| 4b | Prediction-store design: GP std for seed 0 only, every 4th tau, interpolated; FNO-D quantile levels 0.025/0.05/0.95/0.975; pilot predictions as one combined file per model and seed. |
| 4c | Labels for sealed sets were not saved by the first prediction run. Fixed by exporting labels at unseal time; TFIM sealed sets were reopened and logged as RELOAD. |
| 4d | FNO Fourier modes depend on domain length, so inference on the 201-point [0, 10] grid ruined in-window predictions (errors of 29-75%). Fix: a window pass on the 101-point grid for tau <= 5 and an extended pass for tau in (5, 10], spliced at index 101. The pilot sanity check should have been a hard gate before unsealing; it is one from now on. |

Other incidents: the 3.2 final stage ran about 3x slower than estimated because of GPU contention with the GP; an interrupted dry run (95 of 150 pilot files) and an early launch of the full run caused no harm (integrity check removed 0 files).

## 4. Gate checklist
- [x] Phase 1 and 2 checksums verified at entry (3.1)
- [x] Amendment 4 written before any real training
- [x] 5 model variants x 3 families x 10 seeds predicted, no non-finite values (loader validated 1,650 files)
- [x] Models frozen and hashed before any sealed set was opened (150 checkpoints in the freeze manifest)
- [x] Unseal log: 18 UNSEAL lines (expected 18: 6 sealed sets x ... one per set per family) and 24 RELOAD lines, all explained in R15
- [x] Accuracy tables complete with persistence baseline, trivial flags and per-kind breakdown
- [ ] Accuracy bar met: NO. Data re-check passed and documented (R10). The gate accepts this.
- [x] Parameters, run times and peak memory recorded (R6)
- [x] Phase 4 readiness table filled (R13)
- Lock files verified, tag `phase3-locked`: see the lock note and the final lines of the lock block.

## 5. Caveats for the manuscript and later phases
1. **S1 (tau > 5) fails for all models.** A certified horizon beyond tau = 5 is an extrapolation and must be framed that way (Phase 6).
2. **The FNO spliced trajectory can jump at tau = 5**, because the window pass and the extended pass are different forward passes. Phase 6 signals must not read the splice point as a physical feature.
3. **The GP predictive std exists for seed 0 only** and the GP uses weaker (motif39) features. GP vs FNO comparisons must say so.
4. **FNO error at tau = 0 is not zero**; the initial state is not hard-wired into the output.
5. **S3 margin is measured from the observed training range**, not the configured domain (design memo; Fig. 1c and Table 1 must use the frozen definitions, not the project-report wording).
6. **TFIM at tolerance 0.05:** FNO-P exceeds it on only 0-5 tcal trajectories (mean 2.9 over seeds) and some seeds have no failing group. If the preregistered tolerance is 0.05, the TFIM trust-signal analysis may be unestimable or exploratory (plan section 4, step 3.5, action 3).
7. **Pilot dry run:** coverage on the 20 pilot tcal rows was 0.65 (LFIM) and 0.70 (XXZ) at alpha = 0.1, against 0.90 nominal. With n = 20 on both sides the SD of one estimate is about 0.1, so this is a flag, not a finding. Phase 4 step 4.1 must re-check on the real 240/240 sets.
8. No hypothesis is resolved here. Any model comparison from K1-K5 is tested in Phase 7 on the locked predictions.
9. Open from Phase 1: the Cook thesis discrepancy and cited-by lookups (day-6 literature sweep and submission-day sweep).

## 6. Paths
Tables `results/phase3/tables/`; logs `results/phase3/logs/`; figures `results/phase3/figures/`; predictions, labels, checkpoints and `manifest.json` under `data/predictions/`; code `src/qmodels/`, `src/qdata/pred_loader.py`, `src/qdata/pilot_loader.py`, `phases/phase3_models/`; locks `locks/phase3.sha256`, `locks/phase3_lock_note.md`.

## 7. Handover to Phase 4
- Entry check: `git describe --tags --exact-match phase3-locked`, then `sha256sum -c locks/phase1.sha256 locks/phase2.sha256 locks/phase3.sha256 --quiet`.
- Read predictions only through `src/qdata/pred_loader.py` (`load_pred`, `load_labels`, `point_prediction`, `quantiles`). FNO variants return the spliced trajectory (window pass up to tau = 5, extended pass beyond).
- Ensembles in Phase 4 are formed from the 10 saved FNO-P seeds. One calibration draw of 240 has a coverage SD of about 1.9 pp at alpha = 0.1, so the 200 re-partitions are essential.
- Phase 5: S3 margin (1st-percentile margin is 0.001-0.003); LFIM and XXZ cell results are noisy (median 7 trajectories per cell).
- Phase 6: calibration labels stop at tau = 5. The horizon observable is m_z for TFIM and LFIM and c_zz for XXZ.
