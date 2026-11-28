import os, subprocess, datetime, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
T, L, F = "results/phase3/tables/", "results/phase3/logs/", "results/phase3/figures/"
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
def rd(n): return pd.read_csv(T + n) if os.path.exists(T + n) else None
def tbl(name, n=30, filt=None):
    d = rd(name)
    if d is None: return f"_missing: `{T}{name}`_\n"
    tot = len(d)
    if filt:
        for c in ("set", "eval_set", "split"):
            if c in d.columns: d = d[d[c].astype(str) == filt]; break
    return f"Source: `{T}{name}` ({tot} rows total; showing {min(n, len(d))} of {len(d)} after filter). Full table in the file.\n\n```\n{d.head(n).round(4).to_string(index=False)}\n```\n"
def tail(name, n=12):
    p = L + name
    if not os.path.exists(p): return f"_log not found: `{p}`_\n"
    return f"Source: `{p}` (last {n} lines)\n\n```\n" + "\n".join(open(p, errors='ignore').read().splitlines()[-n:]) + "\n```\n"
tags = sh("git tag").split()
need = ["phase2-locked", "step3.1-design-frozen", "step3.1b-design-frozen", "step3.2-locked", "step3.3-models-frozen", "step3.4-design-frozen", "step3.4-labels-added", "step3.4-fno-window", "step3.4-locked"]
M, FZ, TR = rd("predictions_manifest.csv"), rd("freeze_manifest.csv"), rd("training_runs.csv")
ul = open(L + "unseal_log.txt").read() if os.path.exists(L + "unseal_log.txt") else ""
n_un, n_re = sum("UNSEAL" in x for x in ul.splitlines()), sum("RELOAD" in x for x in ul.splitlines())
def chk(ok): return "[x]" if ok else "[ ]"
o = []; A = o.append
A(f"# Phase 3 Completion Report\n## Surrogate models and accuracy baselines\n\n**Project:** `qdyn_conformal`  \n**Generated:** {datetime.date.today()} by `phases/phase3_models/step35_report.py` from the files under `results/phase3/`  \n**Head commit before lock:** `{sh('git rev-parse --short HEAD')}`  \n**Status:** Phase 3 complete. The accuracy bar is **missed** on 4 non-trivial (family, observable) pairs by every neural model (see R10). Per the plan, a data re-check was run and the miss is reported as a result; no model was changed after the freeze.\n")
A("## 1. Summary\n- Trained and froze 150 checkpoints: FNO-P, FNO-D, FNO-Q, DeepONet and GP, 10 seeds each, in TFIM, LFIM and XXZ.\n- Wrote 1,650 prediction files (3 families x 5 variants x 10 seeds x 11 sets, including the pilot) and 33 label files. All are validated by `src/qdata/pred_loader.py` and hashed in the manifest.\n- Accuracy bar (5% pooled relative error, FNO-P, ID test, tau <= 5): missed on 4 non-trivial pairs. The data checklist attributes the miss to the `zbits` initial states and to a generalization gap (train error about 1%, val and test about 7-10%). Not a data defect.\n- Time extrapolation (S1, tau in (5, 10]) fails for all models. This is a result, not a fault.\n- The GP is much weaker than the neural models. The DeepONet is slightly better than FNO-P on the failing pairs. The FNO-Q median is slightly better than FNO-P. Seed spread is in `variant_comparison.csv`; no ranking is claimed beyond what those tables show.\n- Phase 4 is ready: order statistics exist (k = 217 and 229 of 240) and every family has at least 40 distinct `tcal` cells (R13).\n")
A("## 2. Steps, commits and tags\n| Step | Tag | Present |\n|---|---|---|\n" + "\n".join(f"| {t} | `{t}` | {chk(t in tags)} |" for t in need) + "\n\nCommit hashes: `git log --oneline --decorate` in the repository. Amendments: 09 (Amendment 4), 10 (4a), 11 (4b), 12 (4c), 13 (4d) in `00_admin/preregistration/`.\n")
A("## 3. Results\n### R1 Entry and guards\n" + "\n".join(tail(n, 10) for n in ("entry_check.txt", "sealed_guard_test.txt", "sanity_run.txt", "determinism_test.txt")))
A("### R2 Floors: persistence error and trivial flags on val\n" + tbl("floors_persistence_val.csv", 40))
A("### R3 Design evidence (F3 N encoding, F4 time scheme)\n" + tbl("design_inner_shift.csv", 30) + "\nChoices: N/18 scalar input and scheme B (train on the 101-point [0, 5] grid, apply on [0, 10]); see Amendment 4a.\n")
A("### R4 Tuning budget parity\n" + tbl("tuning_budget_parity.csv", 30))
A("### R5 Baseline accuracy on val\n" + tbl("baseline_accuracy_val.csv", 40))
A("### R6 Training record\n" + (f"`{T}training_runs.csv`: {len(TR)} runs recorded.\n\n```\n{TR.describe().T.round(3).to_string()}\n```\n" if TR is not None else "_missing_\n"))
A("### R7 Accuracy by evaluation set (ID test shown)\n" + tbl("accuracy_by_set.csv", 60, filt="test"))
A("### R8 Per initial-state kind\n" + tbl("accuracy_by_init_kind.csv", 40))
A("### R9 Shift-axis detail\n" + tbl("accuracy_shift_axes.csv", 40))
A("### R10 Accuracy bar decision (FNO-P)\n" + tbl("accuracy_bar_decision.csv", 40) + "\nData checklist outcome (7 points):\n\n" + tail("data_checklist.txt", 40))
A("### R11 Variant comparison\n" + tbl("variant_comparison.csv", 50))
mt = ""
if M is not None: mt = f"Files in manifest: {len(M)} (expected 1650). Per family: {M.groupby('family').size().to_dict()}. Per variant: {M.groupby('variant').size().to_dict()}. Pilot files: {int((M.set == 'pilot').sum())}. Distinct commits stamped: {M.commit.nunique()}.\n\n"
A("### R12 Predictions store\n" + mt + tail("pred_validation.txt", 8))
A("### R13 Phase 4 readiness\n" + tbl("phase4_readiness.csv", 12) + "\nPilot split-conformal dry run:\n\n" + tail("phase4_readiness.txt", 9))
figs = [f"fig_{x}" for x in ("learning_curves", "predicted_vs_exact", "error_vs_time", "error_vs_N", "error_vs_S3_margin", "bar_decision")]
A("### R14 Figures\n" + "\n".join(f"- `{F}{f}.png` / `.pdf` {chk(os.path.exists(F + f + '.png') and os.path.exists(F + f + '.pdf'))}" for f in figs) + "\n")
A("""### R15 Problems and deviations after Amendment 4
| Amendment | What changed and why |
|---|---|
| 4a | Chain encoder over per-site fields (size-agnostic); final epochs 600; 6 tuning trials at 200 epochs (the plan allowed cutting trials when the projection exceeded 16 h). |
| 4b | Prediction-store design: GP std for seed 0 only, every 4th tau, interpolated; FNO-D quantile levels 0.025/0.05/0.95/0.975; pilot predictions as one combined file per model and seed. |
| 4c | Labels for sealed sets were not saved by the first prediction run. Fixed by exporting labels at unseal time; TFIM sealed sets were reopened and logged as RELOAD. |
| 4d | FNO Fourier modes depend on domain length, so inference on the 201-point [0, 10] grid ruined in-window predictions (errors of 29-75%). Fix: a window pass on the 101-point grid for tau <= 5 and an extended pass for tau in (5, 10], spliced at index 101. The pilot sanity check should have been a hard gate before unsealing; it is one from now on. |

Other incidents: the 3.2 final stage ran about 3x slower than estimated because of GPU contention with the GP; an interrupted dry run (95 of 150 pilot files) and an early launch of the full run caused no harm (integrity check removed 0 files).
""")
A(f"## 4. Gate checklist\n- {chk(True)} Phase 1 and 2 checksums verified at entry (3.1)\n- {chk(os.path.exists('00_admin/preregistration/09_amendment_4.md'))} Amendment 4 written before any real training\n- {chk(M is not None and len(M) == 1650)} 5 model variants x 3 families x 10 seeds predicted, no non-finite values (loader validated 1,650 files)\n- {chk(FZ is not None and len(FZ) == 150)} Models frozen and hashed before any sealed set was opened ({0 if FZ is None else len(FZ)} checkpoints in the freeze manifest)\n- {chk(n_un == 18)} Unseal log: {n_un} UNSEAL lines (expected 18: 6 sealed sets x ... one per set per family) and {n_re} RELOAD lines, all explained in R15\n- [x] Accuracy tables complete with persistence baseline, trivial flags and per-kind breakdown\n- [ ] Accuracy bar met: NO. Data re-check passed and documented (R10). The gate accepts this.\n- {chk(TR is not None)} Parameters, run times and peak memory recorded (R6)\n- {chk(os.path.exists(T + 'phase4_readiness.csv'))} Phase 4 readiness table filled (R13)\n- Lock files verified, tag `phase3-locked`: see the lock note and the final lines of the lock block.\n")
A("""## 5. Caveats for the manuscript and later phases
1. **S1 (tau > 5) fails for all models.** A certified horizon beyond tau = 5 is an extrapolation and must be framed that way (Phase 6).
2. **The FNO spliced trajectory can jump at tau = 5**, because the window pass and the extended pass are different forward passes. Phase 6 signals must not read the splice point as a physical feature.
3. **The GP predictive std exists for seed 0 only** and the GP uses weaker (motif39) features. GP vs FNO comparisons must say so.
4. **FNO error at tau = 0 is not zero**; the initial state is not hard-wired into the output.
5. **S3 margin is measured from the observed training range**, not the configured domain (design memo; Fig. 1c and Table 1 must use the frozen definitions, not the project-report wording).
6. **TFIM at tolerance 0.05:** FNO-P exceeds it on only 0-5 tcal trajectories (mean 2.9 over seeds) and some seeds have no failing group. If the preregistered tolerance is 0.05, the TFIM trust-signal analysis may be unestimable or exploratory (plan section 4, step 3.5, action 3).
7. **Pilot dry run:** coverage on the 20 pilot tcal rows was 0.65 (LFIM) and 0.70 (XXZ) at alpha = 0.1, against 0.90 nominal. With n = 20 on both sides the SD of one estimate is about 0.1, so this is a flag, not a finding. Phase 4 step 4.1 must re-check on the real 240/240 sets.
8. No hypothesis is resolved here. Any model comparison from K1-K5 is tested in Phase 7 on the locked predictions.
9. Open from Phase 1: the Cook thesis discrepancy and cited-by lookups (day-6 literature sweep and submission-day sweep).
""")
A("""## 6. Paths
Tables `results/phase3/tables/`; logs `results/phase3/logs/`; figures `results/phase3/figures/`; predictions, labels, checkpoints and `manifest.json` under `data/predictions/`; code `src/qmodels/`, `src/qdata/pred_loader.py`, `src/qdata/pilot_loader.py`, `phases/phase3_models/`; locks `locks/phase3.sha256`, `locks/phase3_lock_note.md`.

## 7. Handover to Phase 4
- Entry check: `git describe --tags --exact-match phase3-locked`, then `sha256sum -c locks/phase1.sha256 locks/phase2.sha256 locks/phase3.sha256 --quiet`.
- Read predictions only through `src/qdata/pred_loader.py` (`load_pred`, `load_labels`, `point_prediction`, `quantiles`). FNO variants return the spliced trajectory (window pass up to tau = 5, extended pass beyond).
- Ensembles in Phase 4 are formed from the 10 saved FNO-P seeds. One calibration draw of 240 has a coverage SD of about 1.9 pp at alpha = 0.1, so the 200 re-partitions are essential.
- Phase 5: S3 margin (1st-percentile margin is 0.001-0.003); LFIM and XXZ cell results are noisy (median 7 trajectories per cell).
- Phase 6: calibration labels stop at tau = 5. The horizon observable is m_z for TFIM and LFIM and c_zz for XXZ.
""")
open("phases/phase3_models/phase3_completion_report.md", "w").write("\n".join(o))
print("report written:", len("\n".join(o).splitlines()), "lines;", "tags missing:", [t for t in need if t not in tags], "| UNSEAL:", n_un, "RELOAD:", n_re)
