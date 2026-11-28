import numpy as np, torch
from qmodels.p3fno import *
from qmodels.p3baselines import ChainDeepONet
G = np.linspace(0, 10, 201); ratios = {"fno_p": [], "don": []}
print("val, tau<=5, pooled error per observable [m_z m_x c_zz e]: saved 201-grid file | live 101-grid pass")
for fam in FAMS:
    tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain"); Xv = cond_std(va, st); Y = va["Y"][:, :101]
    for v in ("fno_p", "don"):
        z = np.load(f"data/predictions/{fam}/{v}/seed0_val.npz"); e201 = pooled_rel(z["pred"][:, :101].astype(np.float64), Y)
        ck = torch.load(f"data/predictions/checkpoints/{fam}/{v}/seed0.pt", map_location=DEV, weights_only=False); cin = Xv.shape[1] + 1
        model = ChainFNO(cin, w=ck["w"], m=ck["m"], p=ck["p"]) if v == "fno_p" else ChainDeepONet(cin, K=ck["cfg"]["K"], width=ck["cfg"]["width"], depth=ck["cfg"]["depth"])
        model.to(DEV).load_state_dict(ck["state"]); model.eval(); e101 = pooled_rel(fwd(model, Xv, G[:101]) * st["scale"], Y)
        ratios[v].append(np.nanmean(e201[:3]) / np.nanmean(e101[:3])); print(f"{fam:5s} {v:6s}", np.round(e201, 3), "|", np.round(e101, 3))
print("ratio 201-grid/101-grid:", {k: np.round(x, 2).tolist() for k, x in ratios.items()})
print("GRID MISMATCH CONFIRMED" if min(ratios["fno_p"]) > 3 and max(ratios["don"]) < 1.5 else "NOT CONFIRMED: paste this output, do not run Block 2")
