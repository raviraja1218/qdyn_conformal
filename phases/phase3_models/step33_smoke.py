import inspect, numpy as np, torch
import qmodels.p3common as c
from qmodels.p3fno import *
print("make_x", inspect.signature(c.make_x))
fam = "tfim"; tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain"); tg = va["times"][:101]
for v, p in (("fno_p", 0.0), ("fno_d", 0.1), ("fno_q", 0.0)):
    m, r = train_variant(fam, v, 32, 12, p, 2, 95, tr, va, st, n_mc=3)
    print(v, "params", r["params"], "val(2 ep)", round(r["val_mean"], 3), "min", round(r["minutes"], 2), {k: round(x, 3) for k, x in r["extra"].items()})
    Xv = cond_std(va, st)[:16]
    if v == "fno_d":
        nd = sum(isinstance(q, torch.nn.Dropout) for q in m.modules()); a, b = fwd(m, Xv, tg, mc=True), fwd(m, Xv, tg, mc=True)
        print("  dropout modules", nd, "| MC passes differ:", float(np.abs(a - b).max()) > 0, "| eval deterministic:", np.array_equal(fwd(m, Xv, tg), fwd(m, Xv, tg)))
        assert float(np.abs(a - b).max()) > 0, "dropout is not active in MC mode"
    if v == "fno_q":
        o = fwd(m, Xv, tg); print("  quantile output shape", o.shape, "head layer:", m.head); assert o.shape[1:] == (101, 5, 4)
print("SMOKE OK")
