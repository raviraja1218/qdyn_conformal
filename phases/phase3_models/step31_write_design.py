import json, datetime
c = json.load(open("results/phase3/tables/design_choice.json")); e = json.load(open("results/phase3/tables/design_encoding.json"))
cfg = dict(phase=3, master_seed=20261126, seed_stage_id=3, n_seeds=10, design_seed_start=90,
  accuracy_bar=dict(metric="pooled_relative_error_amendment3_A1", threshold=0.05, model="FNO-P", set="test", window_tau=[0, 5],
                    aggregation="mean_over_10_seeds_report_sd_and_worst", per="family_observable_pair", trivial_pairs="flag_but_count"),
  inputs=dict(param_features=2, init_encoding=e["enc"], use_N_over_18=c["use_N"]), time_scheme=c["time_scheme"],
  targets=dict(scale="train_pooled_rms_tau<=5", floor=1e-3, loss="masked_mse_equal_weight", physics_penalty=False, clipping=False),
  fno=dict(width=[32, 48, 64], modes=[12, 16], layers=4, pad_frac=0.1, max_params=1_000_000),
  deeponet=dict(depth=[3, 4], width=[128, 256], K=[64, 128], param_match_tolerance=0.25),
  gp=dict(M=[4000, 8000, 12000], kernels=["rbf", "matern52"], hyperparams="ML-II seed0 per family", seeds="10 subsamples"),
  variants=dict(dropout_rates=[0.05, 0.1, 0.2], mc_passes=30, quantile_levels=[0.025, 0.05, 0.5, 0.95, 0.975]),
  tuning=dict(trials_per_class_family=10, epochs_per_trial=200, final_epochs=300, schedule="cosine", optimizer="AdamW", batch=64),
  thresholds=dict(sanity_relerr=0.02, sanity_epochs=2000, determinism_rel=1e-4, projected_hours_max=16),
  prediction_files=dict(dtype="float32", grid_points=201, sets=["train","val","ccal","tcal","test","S2","S2N18","S3","S4a","S4b","pilot"]),
  freeze=dict(tag="step3.3-models-frozen", unseal_script="phases/phase3_models/predict_all.py", unseal_once_per_set=True))
json.dump(cfg, open("configs/phase3.json", "w"), indent=2)
amend = f"""# Amendment 4: Phase 3 model design (written {datetime.date.today()}, before any real model was trained and before any sealed set was opened)
Governed by Amendments 1, 1b, 2, 3. No threshold or hypothesis of earlier documents changes. Values are in `configs/phase3.json`.

1. **Accuracy bar (F1).** Amendment 3 A1 pooled relative error per (family, observable) pair, FNO-P, ID test, tau in [0, 5]; mean over 10 seeds (SD and worst seed reported); bar 5%; trivial pairs counted and flagged. S1 (tau in (5, 10]) is a shift and not part of the bar.
2. **Initial-state encoding (F2), revised.** The loader's 6 size-agnostic features do not identify the initial state: 68.6% (TFIM), 69.6% (LFIM) and 68.5% (XXZ) of train trajectories share an identical 6-feature key (with N) with a trajectory of a different initial state (`results/phase3/logs/sanity_motif.txt`). Candidate: 39 motif features (mean 1-, 2- and 3-site products of per-site Bloch vectors, from `theta`/`phi`). Chosen on `val` by lower mean pooled error over families (`design_encoding.csv`): **{e['enc']}**.
3. **N encoding (F3).** N/18 as input: {c['use_N']} (inner-size-shift on train/val; `design_inner_shift.csv`).
4. **Time axis (F4).** Scheme {c['time_scheme']} (A: full-grid input, loss masked to tau<=5, 10% right padding; B: short training grid), chosen by inner-time-shift.
5. **Targets (F5).** Per-observable scale from train RMS (floor 1e-3); masked MSE; no physics penalty, no hard conservation, no output clipping.
6. **Models (F6 to F9).** FNO-P, FNO-D (dropout, 30 MC passes), FNO-Q (quantiles 0.025/0.05/0.5/0.95/0.975); DeepONet parameter-matched within 25%; exact GP on subsamples (M and kernel chosen on val).
7. **Tuning parity (F10).** 10 trials per (family, class), 200 epochs each; final 300 epochs, cosine schedule, final weights kept.
8. **Seeds (F11).** 10 per model from SeedSequence(20261126, spawn_key=(3, family, model, idx)); design runs use idx >= 90.
9. **Freeze and sealing (F12).** Models frozen and hashed (tag step3.3-models-frozen) before one logged unseal per set in predict_all.py.
10. **Prediction files (F13, F14).** float32, full 201-point grid for every set, plus the pilot; no post-processing.
11. **Sanity run record and deviation.** Threshold 2% on every observable (unchanged). Attempt 1 (loader features, 500 epochs): TFIM and LFIM failed. Attempt 2 (loader features, 2000 epochs): TFIM c_zz 3.4% failed; data checklist passed (observable order, window, scaling, finiteness). Collision diagnostic then found item 2. Attempt 3 (motif features, 2000 epochs) passed with at most 0.33%. Sanity budget fixed at 2000 epochs. These changes were made after seeing the failed attempts; only train and val were used.
12. **Other thresholds.** Determinism relative difference <= 1e-4; projected training <= 16 h (else cut tuning trials to 6, then final epochs to 200; never the 10 seeds).
"""
open("00_admin/preregistration/09_amendment_4.md", "w").write(amend)
open("00_admin/decision_memo/03_phase3_model_design.md", "w").write(
  "# Phase 3 model design memo\nSee Amendment 4 and configs/phase3.json. Checkpoints: data/predictions/checkpoints (Phase 1 folder map); results/phase3 holds hash tables. "
  "Pilot read through new src/qdata/pilot_loader.py; locked loader untouched. Evidence: results/phase3/tables/design_encoding.csv, design_inner_shift.csv, sanity_final.csv, and logs/sanity_*.txt.\n")
print(json.dumps(dict(encoding=e["enc"], **c)))
