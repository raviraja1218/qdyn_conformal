#!/usr/bin/env bash
# Final cumulative re-run of every Phase 6 script in a scratch directory; compares tables and figure data.
set -e
REPO=$(pwd); W=/tmp/p6rerun_final; rm -rf $W
mkdir -p $W/results/phase6/tables $W/results/phase6/logs $W/results/phase6/figures
ln -s $REPO/configs $W/configs; ln -s $REPO/data $W/data
cp $REPO/results/phase6/tables/tcal_failing_counts.csv $W/results/phase6/tables/
export PYTHONPATH=$REPO/src
cd $W
for s in step61b_oracle step62_signals step63_crc step63_trivial step64a_auroc step64b_k5_outcomes step65_figures step65b_splice; do
  python $REPO/phases/phase6_horizons/$s.py > $W/log_$s.txt 2>&1
done
cd $REPO
python phases/phase6_horizons/compare_tables.py $REPO/results/phase6/tables $W/results/phase6/tables
python phases/phase6_horizons/compare_tables.py $REPO/results/phase6/figures $W/results/phase6/figures
