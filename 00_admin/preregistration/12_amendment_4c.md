# Amendment 4c: label export and atomic writes (28 November 2026)
Written after the first launch of `predict_all.py` was stopped (about 2 minutes in, before any metric was computed). Changes nothing in models, configs or prediction logic.
1. `predict_all.py` now writes `data/predictions/{family}/labels_{set}.npz` (ids, obs, times, N, kind, cell, s3_region, params) at the moment each set is loaded, plus `labels_pilot.npz` (observations padded with NaN beyond each pilot set's label length). Reason: metrics must be computed from the stored files, and only this script may unseal a set, so labels have to be exported here rather than re-read elsewhere.
2. Prediction files are written to a temporary name and renamed, so an interrupted run cannot leave a truncated file.
3. Consequence: the six TFIM sealed sets were opened a second time (logged RELOAD). LFIM and XXZ are opened once. No prediction file written by the first launch was changed or deleted except unreadable ones, if any.
