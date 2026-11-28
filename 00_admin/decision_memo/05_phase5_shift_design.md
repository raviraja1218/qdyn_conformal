# Decision memo 05: Phase 5 shift-audit design (28 Nov 2026)

Governed by Amendment 6 (`00_admin/preregistration/15_amendment_6.md`) and `configs/phase5.json`. Deviations from `claude/phase5_execution_plan.md`, all made before any shifted number exists:

1. **Module location.** New code lives in `src/shift_audit/`, not `src/uncertainty/`. The locked Phase 4 guard test scans every file of `src/uncertainty` and fails on shift-set names or `qdata` imports; a Phase 5 data module there would break the locked tests.
2. **Hypothesis labels.** R2 (tested with document 01's H3) and R5, as fixed by Amendment 1b. The plan's "H2 and H5" labels are not used; document 01's H5 is the Phase 6 trust rule.
3. **Band extension** is "repeat the last stored element" (q and sigma), which is exactly the plan's carry-forward rule and needs no change to `apply_band`.
4. **Phase bins** are the Amendment 5 bins (TFIM and XXZ edges 0.1 and 0.25, LFIM by hx edges 0.35 and 0.5), not new Phase 2 edges.
5. **Weighted conformal** is also run on S2 with N as the covariate, so the preregistered clause "not under time or size shift" is testable; S1 has no covariate shift, so its weights are identically 1.
6. **S3 cells** are the extended grid already stored in the labels (14, 80 and 80 cells, none shared with ID cells), so the cluster bootstrap over cells runs on every shift set.
7. **Storage** of interval arrays is small (about 20 to 45 MB per heuristic file); step 5.1 does not need a larger disk estimate than the 800 GB free.
8. **Open choices recorded as proposals in Amendment 6** (to be read and corrected before 5.2 starts): the all-three-families rule for R2(a), the K1 axis list (S4a and S4b pooled), the R5 contrast family and its Holm size, and the H3 efficiency and accuracy rules.
