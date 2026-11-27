#!/bin/bash
cd ~/projects/qdyn_conformal; source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate qdyn_conformal; export PYTHONPATH=src LOG_EVERY=200
L=results/phase3/logs; mkdir -p data/predictions/checkpoints
pids=(); for f in tfim lfim xxz; do python phases/phase3_models/step32_tune.py $f > $L/step32_tune_$f.txt 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p || { echo "TUNING FAILED"; exit 1; }; done; echo "tuning done $(date)"
pids=(); for f in tfim lfim xxz; do python phases/phase3_models/step32_don_final.py $f > $L/step32_don_$f.txt 2>&1 & pids+=($!); done
python phases/phase3_models/step32_gp.py tfim lfim xxz > $L/step32_gp.txt 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait $p || { echo "FINAL STAGE FAILED"; exit 1; }; done; echo "finals done $(date)"
python phases/phase3_models/step32_aggregate.py > $L/step32_aggregate.txt 2>&1; tail -30 $L/step32_aggregate.txt
