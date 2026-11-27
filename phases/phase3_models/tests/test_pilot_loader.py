from qdata.pilot_loader import load_pilot, PILOT_SETS
def test_pilot_counts_ids_grids():
    ids = []
    for f in ("tfim", "lfim", "xxz"):
        for s in PILOT_SETS:
            t = load_pilot(f, s); ids += list(t.ids); assert t.obs.shape[1] == (101 if s in ("train", "val", "ccal", "tcal") else 201), (f, s)
    assert len(ids) == 609 and len(set(ids)) == 609
