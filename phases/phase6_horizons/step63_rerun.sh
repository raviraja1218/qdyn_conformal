#!/usr/bin/env bash
# Cumulative re-run of steps 6.1b, 6.2, 6.3 in a scratch directory; compares with results/phase6/tables.
set -e
REPO=$(pwd); W=/tmp/p6rerun; rm -rf $W
mkdir -p $W/results/phase6/tables $W/results/phase6/logs
ln -s $REPO/configs $W/configs
ln -s $REPO/data $W/data
cp $REPO/results/phase6/tables/tcal_failing_counts.csv $W/results/phase6/tables/
export PYTHONPATH=$REPO/src
cd $W
python $REPO/phases/phase6_horizons/step61b_oracle.py > $W/log_61b.txt 2>&1
python $REPO/phases/phase6_horizons/step62_signals.py > $W/log_62.txt 2>&1
python $REPO/phases/phase6_horizons/step63_crc.py > $W/log_63.txt 2>&1
python $REPO/phases/phase6_horizons/step63_trivial.py > $W/log_63t.txt 2>&1
python $REPO/phases/phase6_horizons/step64a_auroc.py > $W/log_64a.txt 2>&1
python $REPO/phases/phase6_horizons/step64b_k5_outcomes.py > $W/log_64b.txt 2>&1
cd $REPO
python phases/phase6_horizons/compare_tables.py $REPO/results/phase6/tables $W/results/phase6/tables
