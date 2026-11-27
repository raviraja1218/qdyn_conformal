import numpy as np, pandas as pd
from qmodels.p3common import *
rows = []
for fam in FAMS:
    v = load_open(fam, "val"); y = v["Y"]; pred = np.repeat(y[:, :1], y.shape[1], 1)   # initial value held constant
    e = pooled_rel(pred, y)
    for i, o in enumerate(OBS):
        rows.append(dict(family=fam, observable=o, persistence_relerr=e[i], trivial=bool(e[i] < 0.05) if e[i] == e[i] else None))
df = pd.DataFrame(rows); df.to_csv("results/phase3/tables/floors_persistence_val.csv", index=False); print(df.to_string())
