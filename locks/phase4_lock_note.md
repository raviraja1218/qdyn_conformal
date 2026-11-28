# Phase 4 lock note
Locked 2026-11-28T04:53Z on top of commit b71bdff, tag phase4-locked is placed on the lock commit.
Covers: interval and parameter files (data/predictions/intervals, outside git), configs/phase4.json, src/uncertainty,
phases/phase4_uncertainty/*.py, results/phase4 (tables, figures, logs, completion report). Files are read-only (chmod a-w, directories left writable).
Design lock (amendment 5, memo, config) is locks/phase4_design.sha256, written before any coverage number.
Verify: sha256sum -c locks/phase4.sha256 ; sha256sum -c locks/phase4_design.sha256
Table hashes after the full 4.3 and 4.4 re-run were identical to the first run (see the 4.5 commit message).
After this, regenerating anything under these paths counts as an incident (logged entry and amendment).
