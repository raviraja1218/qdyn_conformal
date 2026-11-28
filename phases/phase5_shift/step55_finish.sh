#!/usr/bin/env bash
# Step 5.5: derived-table check, report, cleanup, pre-lock commit, lock, verification, lock commit and tag.
set -euo pipefail
cd ~/projects/qdyn_conformal
export PYTHONPATH=src
P=phases/phase5_shift
echo "=== 1. derived tables and reproducibility file ==="; python $P/step55_derived_check.py
echo; echo "=== 2. report ==="; python $P/step55_report.py 2>&1 | tee results/phase5/logs/step55_report.log | head -3
sed -n '/^## 4. Gate/,/^## 5/p' reports/phase5_completion_report.md
echo "=== 3. cleanup ==="
find . \( -name __pycache__ -o -name .pytest_cache \) -not -path "./data/*" -prune -exec rm -rf {} + || true
echo "=== 4. pre-lock commit ==="
git add phases/phase5_shift/*.py phases/phase5_shift/*.sh reports/phase5_completion_report.md results/phase5/figures results/phase5/supplement results/phase5/logs 'results/phase5/tables/*.csv' 'results/phase5/tables/*.md'
git commit -q -F - <<'MSG'
5.5a figures, supplement, Phase 6 interface check, reproducibility re-run, completion report

Fig. 3, Fig. 5, Table 2 draft, supplement S1-S8, Phase 6 interface check (276 of 276),
full re-run of 5.2 to 5.4 (37 csv/md tables and 3756 arrays identical), report derived from tables.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_013XUGoS9TXxTaE7kyoxRZZ5
MSG
git tag step5.5a-done
git status --short | head -15
echo "=== 5. hash ==="
{ echo configs/phase5.json; find src/shift_audit -name '*.py' | sort; find phases/phase5_shift -type f \( -name '*.py' -o -name '*.sh' \) | sort
  find results/phase5 -type f | sort; find data/predictions/intervals/shift -type f | sort; } > /tmp/p5_lock_files.txt
wc -l < /tmp/p5_lock_files.txt
xargs -d '\n' sha256sum < /tmp/p5_lock_files.txt | LC_ALL=C sort -k2 > locks/phase5.sha256
wc -l locks/phase5.sha256
cat > locks/phase5_lock_note.md <<NOTE
# Phase 5 lock note
Locked $(date -u +%Y-%m-%dT%H:%MZ) on top of commit $(git rev-parse --short HEAD), tag phase5-locked is placed on the lock commit.
Covers: shift interval files (data/predictions/intervals/shift, outside git), configs/phase5.json, src/shift_audit,
phases/phase5_shift (scripts, tests), results/phase5 (tables, figures, supplement, logs, addenda). The shift_runs, traj_flags and weighted_S3 npz files are hashed here but not tracked by git.
Files are read-only (chmod a-w, directories left writable). The completion report (reports/phase5_completion_report.md) sits outside the lock.
Design lock (Amendment 6, memo, config) is locks/phase5_design.sha256, written before any shifted coverage number.
Verify: sha256sum -c locks/phase5.sha256 ; sha256sum -c locks/phase5_design.sha256
Reproducibility: after a full re-run of steps 5.2 to 5.4 all 37 csv/md tables and all 3756 arrays were identical (results/phase5/logs/step55_reproducibility.txt).
After this, regenerating anything under these paths counts as an incident (logged entry and amendment).
NOTE
echo "=== 6. read-only and verification ==="
xargs -d '\n' chmod a-w < /tmp/p5_lock_files.txt
sha256sum -c locks/phase1.sha256 locks/phase2.sha256 locks/phase3.sha256 locks/phase4.sha256 locks/phase5_design.sha256 locks/phase5.sha256 --quiet && echo "sha256sum -c: ALL OK (Phases 1 to 5 and design lock)"
if ( : >> results/phase5/tables/k1_k3_shift.csv ) 2>/dev/null; then echo "WRITE SUCCEEDED (bad)"; else echo "write attempt refused (good)"; fi
echo "=== 7. lock commit and tag ==="
git add locks/phase5.sha256 locks/phase5_lock_note.md
git commit -q -F - <<'MSG'
5.5 phase 5 locked (tables reproduced identically on full re-run)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_013XUGoS9TXxTaE7kyoxRZZ5
MSG
git tag phase5-locked
git log --oneline | head -4; git tag | tail -3
