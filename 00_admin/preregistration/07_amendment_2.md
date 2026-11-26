# Preregistration Amendment 2
Date: 2026-11-26. Written before any full dataset exists (only a pilot, and its superseded v1).
1. Adds N = 18 as an additional S2 system size (100 trajectories per family), evaluated and reported
   separately like N = 14 and 16, excluded from training, validation, calibration and threshold fitting.
   The cut order is unchanged (N = 18 is cut last).
2. Records design details not fixed by documents 01-06: the ID initial-state mixture
   (70% Z bitstrings without single-domain-wall strings, 15% plus, 15% Neel), the S3 region split,
   per-split stored time windows (no tau > 5 labels stored for train, val, calibration), the cell
   definitions, and the group counts per family (4800 ID groups: 2880/720/240/240/720).
3. Relative energy drift uses the floor max(|e0|, 0.01).
Amendment 2 changes no hypothesis, threshold, or statistical protocol.
