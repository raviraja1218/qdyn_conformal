# Phase 5 lock note
Locked 2026-11-28T07:36Z on top of commit ca0e94b, tag phase5-locked is placed on the lock commit.
Covers: shift interval files (data/predictions/intervals/shift, outside git), configs/phase5.json, src/shift_audit,
phases/phase5_shift (scripts, tests), results/phase5 (tables, figures, supplement, logs, addenda). The shift_runs, traj_flags and weighted_S3 npz files are hashed here but not tracked by git.
Files are read-only (chmod a-w, directories left writable). The completion report (reports/phase5_completion_report.md) sits outside the lock.
Design lock (Amendment 6, memo, config) is locks/phase5_design.sha256, written before any shifted coverage number.
Verify: sha256sum -c locks/phase5.sha256 ; sha256sum -c locks/phase5_design.sha256
Reproducibility: after a full re-run of steps 5.2 to 5.4 all 37 csv/md tables and all 3756 arrays were identical (results/phase5/logs/step55_reproducibility.txt).
After this, regenerating anything under these paths counts as an incident (logged entry and amendment).
