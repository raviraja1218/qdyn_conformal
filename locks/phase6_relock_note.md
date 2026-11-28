# Phase 6 lock note: step63_rerun.sh

Date: 2026-11-28. `phases/phase6_horizons/step63_rerun.sh` was locked at step 6.3 and then extended at step 6.4 to also run steps 6.4a and 6.4b (it is the cumulative re-run script). Its hash entry was therefore removed from `locks/phase6_3.sha256` and is held in `locks/phase6_4.sha256` in its final form. No table, data file or other script changed. The cumulative re-run reproduced all 87 tables identically (log: /tmp/p6_rerun_lock64.log, outside the locked tree).
