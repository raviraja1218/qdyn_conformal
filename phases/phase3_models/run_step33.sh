#!/bin/bash
cd ~/projects/qdyn_conformal; source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate qdyn_conformal; export PYTHONPATH=src LOG_EVERY=200; L=results/phase3/logs
pids=(); for f in tfim lfim xxz; do python phases/phase3_models/step33_dropout.py $f > $L/step33_dropout_$f.txt 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p || { echo "DROPOUT SELECTION FAILED"; exit 1; }; done; echo "dropout done $(date)"
pids=(); for f in tfim lfim xxz; do python phases/phase3_models/step33_finals.py $f > $L/step33_finals_$f.txt 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p || { echo "FINALS FAILED"; exit 1; }; done; echo "finals done $(date)"
python phases/phase3_models/step33_aggregate.py > $L/step33_aggregate.txt 2>&1; tail -40 $L/step33_aggregate.txt
