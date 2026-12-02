# Phase 8 step 8.1 decisions (2026-12-02)

Phase 7 is frozen (tag final-frozen, commit 10df4da). Files covered by locks/final.sha256 change only through
a new tag final-frozen-r1, a written note here, and a new lock file locks/final_r1.sha256.

## Decided
1. Title: drop "certified". Working title (12 words, limit 20):
   "Coverage audit and trust horizons for neural-operator surrogates of spin-chain quantum dynamics".
   The words "certified" and "certifies" are used only for the in-distribution conformal risk control guarantee,
   never for shifted data. Re-check the Phase 1 novelty sentence against this rule in step 8.6.
2. Table 1 stays as built (5% accuracy bar and in-distribution coverage). Family, parameter-range and shift
   definitions go into Methods or a supplementary table. Display items stay at 7 of 8. No frozen file changes.
3. Preprint: decide in step 8.8, once the manuscript exists. arXiv endorsement and posting logistics were not researched.

## Not decided yet
4. Authors, affiliations, corresponding author, mentor as co-author or acknowledgement. Needed for LICENSE holder,
   Author contributions, Competing interests, CITATION.cff and .zenodo.json.

## Batch final-frozen-r1 (do once, after item 4 is decided)
- LICENSE: fill the copyright holder placeholder.
- Fig. 5 legend (paper/figures/legends.md): add that the white gap in the left panel separates in-distribution
  time bins (0 to 5) from the S1 shift (5 to 10), if the legend does not already say so.
- README.md: public-facing edits in step 8.2 (private paths, repository URL, DOI badges) if needed.
- Optional cosmetics: Fig. 2 name the dashed nominal lines; Fig. 4 move the alpha annotation off the S3 marker.
  Any figure edit is redrawn from its unchanged data table and rechecked with step73_check.py.
Each r1 change gets its own line in this memo with the reason.

## Correction (2026-12-02, same day)
The Fig. 5 legend already states that tau 0 to 5 is in distribution and tau 5 to 10 is shift S1 (white line).
No legend change is needed; it is removed from the final-frozen-r1 batch.
