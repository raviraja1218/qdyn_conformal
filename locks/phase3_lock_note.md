# Phase 3 lock note
Locked: 2026-11-28T03:07Z, after commit 07c4067. Tag: phase3-locked.
Covers: checkpoints and all 1,650 prediction files plus 33 label files and manifest.json (data/predictions), configs/phase3.json, src/qmodels, src/qdata/pred_loader.py and pilot_loader.py, results/phase3, phases/phase3_models (including the completion report), and the Phase 3 amendments.
Entries in locks/phase3.sha256: 2076.
Verify: sha256sum -c locks/phase1.sha256 locks/phase2.sha256 locks/phase3.sha256 --quiet (prints nothing when clean).
Changing anything under these paths needs an incident entry and an amendment; results from such a change are labelled post hoc.
