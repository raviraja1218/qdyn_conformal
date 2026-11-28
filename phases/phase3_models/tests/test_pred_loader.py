import numpy as np, pytest
from qdata.pred_loader import *
def test_every_variant_loads_and_is_finite():
    for v in VARIANTS:
        for s in ("train", "ccal", "test", "pilot"):
            d = load_pred("tfim", v, 0, s); assert d["point"].shape[2] == 4 and np.isfinite(d["point"]).all()
def test_fno_splice_uses_window_pass_up_to_tau5():
    d = load_pred("lfim", "fno_p", 3, "val"); assert np.array_equal(d["point"][:, :101], d["pred_win"].astype(np.float64)); assert d["point"].shape[1] == 201
    q = load_pred("lfim", "fno_q", 3, "val"); assert quantiles("fno_q", q).shape[1:] == (201, 5, 4)
def test_tampered_ids_rejected():
    L = load_labels("xxz", "test"); z = np.load(pred_path("xxz", "don", 0, "test")); d = {k: z[k] for k in z.files}; d["ids"] = d["ids"][::-1].copy()
    with pytest.raises(AssertionError): validate(d, L, "don", 0, "test")
def test_missing_set_rejected():
    with pytest.raises(FileNotFoundError): load_pred("tfim", "fno_p", 0, "nope")
