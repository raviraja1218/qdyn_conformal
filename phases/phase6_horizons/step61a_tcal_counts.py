"""Step 6.1a: failing-trajectory counts on tcal (open set) against the minimum rule."""
import numpy as np, pandas as pd
from horizons import p6data as P

EPS, EPS_E = 0.05, 0.01
H = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
rows = []
for fam in P.FAMILIES:
    lab = P.load_labels_p6(fam, "tcal")
    cell = lab["cell"]
    plan = [(H[fam], EPS, "primary")]
    plan.append(("e", EPS_E, "secondary"))
    if fam == "xxz":
        plan.append(("m_z", EPS, "sanity"))
    for obs, eps, role in plan:
        j = P.OBS.index(obs)
        for s in range(10):
            d = P.load_p6(fam, "fno_p", s, "tcal")
            fail = (np.abs(d["point"][:, :, j] - d["y"][:, :, j]) > eps).any(1)
            n_g = len(np.unique(cell)); n_fg = len(np.unique(cell[fail]))
            rows.append(dict(family=fam, obs=obs, role=role, eps=eps, seed=s, n_traj=len(fail),
                             n_fail_traj=int(fail.sum()), n_groups=n_g, n_fail_groups=n_fg,
                             meets_min_rule=bool(n_g >= 30 and n_fg >= 1)))
df = pd.DataFrame(rows)
df.to_csv("results/phase6/tables/tcal_failing_counts.csv", index=False)
g = df.groupby(["family", "obs", "role"]).agg(n_traj=("n_traj", "first"), n_groups=("n_groups", "first"),
        fail_min=("n_fail_traj", "min"), fail_med=("n_fail_traj", "median"), fail_max=("n_fail_traj", "max"),
        fail_groups_min=("n_fail_groups", "min"), seeds_meeting_rule=("meets_min_rule", "sum"))
print(g.to_string())
