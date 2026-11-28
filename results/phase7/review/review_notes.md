# Phase 7 review packet (for mentor or faculty reviewer)

Project: qdyn_conformal. Branch main. Tag to review: step7.4-done plus the commit that adds this file.

## What to review (in this order, about 2 hours)
1. Claims: results/phase7/tables/claim_map.csv (38 claims, each tied to a locked table) and hypothesis_verdicts.csv.
2. Statistics: results/phase7/tables/holm_family.csv (12 tests, Holm at familywise 0.05; p at floor 0.001 enter as 0.001).
3. Figures 1 to 5: results/phase7/review/figures_contact_sheet.png, then paper/figures/. Legends in paper/figures/legends.md.
4. Tables 1 and 2: paper/tables/. Table 2 coverage columns are simultaneous coverage; K1 uses pointwise coverage. The table note says so.
5. Reproducibility: README.md, then bash phases/phase7_final/demo.sh (light level about 6 s; with data about 81 s).
6. Novelty: 00_admin/novelty_log/02_sweep2_2026-11-28.md.

## Questions for the reviewer
- Is any sentence in the legends or tables stronger than the number beside it?
- Are the exploratory items clearly labelled exploratory (TFIM family view, R4, mp_pw)?
- Does the H5 wording ("supported for spread and drift on LFIM and XXZ in distribution") overreach, given no numeric threshold was preregistered?
- Is anything in figures unreadable at 7.09 in width or in greyscale?

## Known limitations already disclosed
TFIM exploratory; S1 splice at tau = 5; half-width signal depends on time only; old-convention loss gap;
e0 read at t = 0; GP single seed; ACI uses oracle feedback; weighted conformal vacuous on S2 and TFIM S3;
K4 AUROC shares a time trend; placebo missed two TFIM cells; two memos written after results;
H1 not met on 4 of 12 pairs (reported as such).

## Placeholders to fill before release
LICENSE copyright holder; Zenodo DOI; GitHub remote (none yet); which data go into the archive (data is 20 GB).

## How to report back
Write findings as a list: location, what is wrong, severity. Anything that changes a claim is fixed in the claim, never in a result.
