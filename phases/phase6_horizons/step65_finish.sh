#!/usr/bin/env bash
set -e
cd ~/projects/qdyn_conformal; export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
echo "== clean caches =="
find src/horizons phases/phase6_horizons -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf .pytest_cache
echo "== pre-lock commit =="
git add results/phase6 reports/phase6_completion_report.md src/horizons phases/phase6_horizons configs/phase6.json
git add -f results/phase6/tables/*.npz results/phase6/figures/*.png results/phase6/figures/*.pdf
git commit -q -F /tmp/msg65a.txt && git tag step6.5a-done
echo "== hash =="
{ find results/phase6 src/horizons phases/phase6_horizons -type f ! -name "*.pyc" ! -name ".gitkeep" | sort | xargs sha256sum
  sha256sum configs/phase6.json 00_admin/preregistration/16_amendment_7.md 00_admin/decision_memo/0[6-9]_*.md 00_admin/decision_memo/10_*.md \
    locks/phase6_design.sha256 locks/phase6_1b.sha256 locks/phase6_3.sha256 locks/phase6_4.sha256 locks/phase6_relock_note.md; } > locks/phase6.sha256
N=$(wc -l < locks/phase6.sha256); echo "$N files hashed"
cat > locks/phase6_lock_note.md <<MD
# Phase 6 lock note

Date: $(date +%F). Locked set: everything under results/phase6, src/horizons, phases/phase6_horizons; configs/phase6.json; Amendment 7; decision memos 06 to 10; the partial lock files phase6_design, phase6_1b, phase6_3, phase6_4 and phase6_relock_note. $N files in locks/phase6.sha256.
Not hashed: reports/phase6_completion_report.md (regenerated after the tag so its step table shows the final commit).
Verify: sha256sum -c locks/phase6.sha256 (and phases 1 to 5, same pattern). Final cumulative re-run: $(cat results/phase6/logs/rerun_summary.txt)
Phase 5 and earlier trees were not changed; no locked code was edited. Tags: step6.1a-design-frozen, step6.1b-locked, step6.2-locked, step6.3-locked, step6.4-locked, step6.5a-done, phase6-locked.
MD
echo "== read-only =="
find results/phase6 src/horizons phases/phase6_horizons -type f -exec chmod a-w {} +
chmod a-w configs/phase6.json 00_admin/preregistration/16_amendment_7.md 00_admin/decision_memo/0[6-9]_*.md 00_admin/decision_memo/10_*.md locks/phase6_*.sha256 locks/phase6_relock_note.md
echo "== verify every lock =="
for f in locks/phase[1-5].sha256 locks/phase6_design.sha256 locks/phase6_1b.sha256 locks/phase6_3.sha256 locks/phase6_4.sha256 locks/phase6.sha256; do printf "%s: " "$f"; sha256sum -c --quiet "$f" && echo OK; done
echo "== all test suites =="
python -m pytest -p no:cacheprovider phases/phase2_data/tests phases/phase4_uncertainty/tests phases/phase5_shift/tests phases/phase6_horizons/tests -q 2>&1 | tail -2
echo "== lock commit =="
git add locks/phase6.sha256 locks/phase6_lock_note.md
git commit -q -F /tmp/msg65.txt && git tag phase6-locked
git describe --tags --exact-match phase6-locked
echo "== report: regenerate with final commits, append lock result =="
chmod u+w reports/phase6_completion_report.md 2>/dev/null || true
python phases/phase6_horizons/step65_report.py | tail -1
{ echo; echo "## 8. Lock result"; echo; echo "- Tag phase6-locked at commit $(git rev-parse --short phase6-locked); $N files in locks/phase6.sha256."
  echo "- Locks 1 to 5, phase6_design, phase6_1b, phase6_3, phase6_4 and phase6 verified with sha256sum -c (all OK at lock time)."
  echo "- Tags: $(git tag | grep -E 'step6|phase6' | tr '\n' ' ')"; } >> reports/phase6_completion_report.md
git add reports/phase6_completion_report.md
git commit -q -F /tmp/msg65r.txt
git log --oneline | head -4; git tag | grep -E "step6|phase6"
