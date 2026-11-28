import sys, os, numpy as np
a, b = sys.argv[1], sys.argv[2]
bad, n = [], 0
for f in sorted(os.listdir(b)):
    pa, pb = os.path.join(a, f), os.path.join(b, f)
    if not os.path.exists(pa): bad.append((f, "missing in repo")); continue
    n += 1
    if f.endswith(".csv"):
        if open(pa, "rb").read() != open(pb, "rb").read(): bad.append((f, "csv bytes differ"))
    elif f.endswith(".npz"):
        za, zb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
        if sorted(za.files) != sorted(zb.files): bad.append((f, "keys differ")); continue
        for k in za.files:
            if not np.array_equal(za[k], zb[k], equal_nan=True) if za[k].dtype.kind in "fc" else not np.array_equal(za[k], zb[k]):
                bad.append((f, k))
print(f"compared {n} files; differences: {len(bad)}")
for x in bad[:20]: print("  DIFF", x)
print("IDENTICAL" if not bad else "NOT IDENTICAL")
