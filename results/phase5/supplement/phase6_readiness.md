# Phase 6 interface readiness (Phase 5)

- conformal parameter stores checked: 36, all pass: True
- heuristic arrays checked: 216, all pass: True
- compound-window bands are built at T=201 from stores of 101 points, extended by repeating the last element (`shift_audit.apply.extend_last`); columns 101-200 are the tau in (5,10] window.
- band width is constant over columns 100-200 for every store (max range reported in the CSV).
- heuristic arrays have t_start + T = 201 (S1 stored for columns 101-200, the other sets for the full 201 grid).
- crossed-band shares are descriptive; Phase 6 sorts or clips as its own design fixes.
- this is an interface check; no coverage claim is made from it.

- Excluded from this interface: mp_pw (Phase 4 exploratory Mondrian by phase bin; its 3 stored entries are phase bins, not time points, so apply.extend_last must not be used on it).
