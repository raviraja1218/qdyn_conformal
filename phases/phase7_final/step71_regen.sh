#!/usr/bin/env bash
# Regenerate phase 3 and phase 4 derived tables from stored predictions in a scratch dir.
# Inputs produced by other steps (floors, step43 tables) are copied from the repo and excluded
# from the comparison. step43 is NOT run (it writes into data/predictions/intervals).
set -uo pipefail
REPO=$(pwd); W=/tmp/p7regen; M=/tmp/p7_marker; IN=/tmp/p7_inputs.txt
rm -rf "$W"; mkdir -p "$W/results/phase3/tables" "$W/results/phase3/logs" "$W/results/phase4/tables" "$W/results/phase4/logs"
ln -s "$REPO/configs" "$W/configs"; ln -s "$REPO/data" "$W/data"
: > "$IN"
cp_in() { cp "$REPO/results/$1/tables/$2" "$W/results/$1/tables/$2" && echo "$1/$2" >> "$IN"; }
cp_in phase3 floors_persistence_val.csv
for f in conformal_canonical.csv conformal_repartition_summary.csv conformal_repartition_runs.csv.gz heuristic_coverage.csv heuristic_coverage_runs.csv; do cp_in phase4 "$f"; done
touch "$M"; sleep 1
cd "$W"; export PYTHONPATH="$REPO/src"
for s in phases/phase3_models/step34_metrics.py phases/phase4_uncertainty/step44_statistics.py; do
  n=$(basename "$s" .py)
  if python "$REPO/$s" > "/tmp/p7_$n.log" 2>&1; then echo "$n done"; else echo "$n FAILED"; tail -8 "/tmp/p7_$n.log"; exit 1; fi
done
cd "$REPO"
n=$(find "$REPO/data/" -type f -newer "$M" 2>/dev/null | wc -l)
echo "files under data/ modified during regeneration: $n"
[ "$n" -eq 0 ]
