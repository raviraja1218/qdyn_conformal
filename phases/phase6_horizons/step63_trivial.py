"""Count seeds whose CRC choice is the trivial 'never stop' rule (lambda = inf) or unestimable."""
import numpy as np, pandas as pd
rows = []
for fam in ("tfim", "lfim", "xxz"):
    z = np.load(f"results/phase6/tables/crc_{fam}.npz")
    for k in z.files:
        if k.endswith("__lam"):
            sg, a, _ = k.split("__"); lam = z[k][:10]
            rows.append(dict(family=fam, signal=sg, alpha=float(a[1:]), n_seeds=10,
                             never_stop=int(np.isinf(lam).sum()), unestimable=int(np.isnan(lam).sum())))
df = pd.DataFrame(rows).sort_values(["family", "alpha", "signal"])
df.to_csv("results/phase6/tables/crc_trivial_counts.csv", index=False)
print(df.to_string(index=False))
