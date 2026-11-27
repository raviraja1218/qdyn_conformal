# Phase 3 model design memo
See Amendment 4 and configs/phase3.json. Checkpoints: data/predictions/checkpoints (Phase 1 folder map); results/phase3 holds hash tables. Pilot read through new src/qdata/pilot_loader.py; locked loader untouched. Evidence: results/phase3/tables/design_encoding.csv, design_inner_shift.csv, sanity_final.csv, and logs/sanity_*.txt.

## Update 4a
Chain encoder adopted for neural models, GP on motif39, 600 final epochs, 6 tuning trials. See 10_amendment_4a.md and results/phase3/tables/design_gap.csv.
