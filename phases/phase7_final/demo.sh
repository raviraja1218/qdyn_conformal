#!/usr/bin/env bash
# One-command demo.  bash phases/phase7_final/demo.sh [--with-data]
# Default (no data download): re-run the statistics layer and the display-item scripts from the tracked locked tables
# and check that they reproduce the committed files exactly.
# --with-data: also regenerate the Phase 3 and 4 derived tables from the prediction store (./data or $DATA_DIR) in a
# scratch directory and re-simulate a few trajectories exactly (sets test and S3).
set -uo pipefail
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
T0=$(date +%s); fail=0; WITH_DATA=0; [ "${1:-}" = "--with-data" ] && WITH_DATA=1
if [ -n "$(git status --porcelain paper results/phase7 2>/dev/null)" ]; then echo "paper/ or results/phase7 has uncommitted changes; demo refuses to overwrite them."; exit 2; fi
run() { n=$1; shift; if "$@" > "/tmp/demo_$n.log" 2>&1; then echo "  ok   $n"; else echo "  FAIL $n"; tail -6 "/tmp/demo_$n.log"; fail=1; fi; }
echo "== 1. lock verification"; lk=$(bash phases/phase7_final/verify_locks.sh); [ $? -eq 0 ] || fail=1; echo "$lk" | grep -v "^SUPERSEDED" | tail -12
echo "== 2. statistics layer"; for s in step72_holm step72_verdicts step72_verdicts_add step72_claims; do run $s python phases/phase7_final/$s.py; done
echo "== 3. display items"; for s in step73_tables step73_fig2 step73_fig4; do run $s python phases/phase7_final/$s.py; done
echo "== 4. comparison with the committed files"
if git diff --exit-code --stat -- results/phase7/tables paper/tables/table1.csv paper/tables/table2.csv paper/figures/fig2_coverage_width_data.csv paper/figures/fig4_risk_horizon_auroc_data.csv; then
  echo "  all regenerated tables and figure data identical to the committed versions"; else fail=1; fi
git checkout -q -- paper results/phase7
if [ $WITH_DATA -eq 1 ]; then
  echo "== 5. Phase 3 and 4 derived tables from the prediction store (scratch directory)"
  if [ ! -e data ] && [ -n "${DATA_DIR:-}" ]; then ln -s "$DATA_DIR" data; fi
  [ -e data/predictions ] || { echo "  data/predictions not found; see DATA.md (set DATA_DIR)"; exit 2; }
  run regen bash phases/phase7_final/step71_regen.sh; run compare python phases/phase7_final/step71_compare.py /tmp/p7regen "$(pwd)"; tail -3 /tmp/demo_compare.log
  echo "== 6. exact-diagonalization spot-check (quick)"; ED_QUICK=1 run ed python phases/phase7_final/step71_ed_spotcheck.py; tail -3 /tmp/demo_ed.log
  git checkout -q -- results/phase7
fi
echo; [ $fail -eq 0 ] && echo "DEMO PASS ($(( $(date +%s) - T0 )) s)" || echo "DEMO FAIL ($(( $(date +%s) - T0 )) s)"; exit $fail
