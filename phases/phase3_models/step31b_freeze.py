import json, datetime, numpy as np, pandas as pd
from qmodels.p3common import *
# 1) determinism of the chain-encoder model
fam = "tfim"; tr = load_open(fam, "train"); st = make_stats(tr, True, "chain"); sub = take(tr, np.arange(200))
X = cond_std(sub, st); Y = (sub["Y"][:, :101] / st["scale"]).astype(np.float32); tg = tr["times"][:101]; seed = seed_for(fam, 95, 90); ps = []
for _ in range(2):
    set_seed(seed); m = ChainFNO(X.shape[1] + 1).to(DEV); fit(m, X, Y, tg, 101, 30, seed, bs=25); ps.append(predict(m, X, tg))
det = float(np.abs(ps[0] - ps[1]).max() / (np.abs(ps[0]).max() + 1e-12)); print("chain determinism:", det, "PASS" if det <= 1e-4 else "FAIL"); assert det <= 1e-4
# 2) compute projection from measured numbers
g = pd.read_csv("results/phase3/tables/design_gap.csv"); tm = pd.read_csv("results/phase3/tables/timing_table.csv")
f = float((g[g.variant == "C_chain_w32"].minutes * 60 / 1000).mean()); d = float(tm[tm.model == "don"].sec_per_epoch.median() * 1.25)
hours = (90 * 600 * f + 30 * 600 * d + 18 * 200 * f + 18 * 200 * d + 9 * 200 * f) / 3600 + 1.5
print(f"s/epoch FNO-chain {f:.2f}, DeepONet est {d:.2f}; projected hours {hours:.1f} (limit 16)"); assert hours <= 16
mean = g.groupby("variant").val_mean.mean(); c = g[g.variant == "C_chain_w32"].set_index("family")
# 3) config
cfg = json.load(open("configs/phase3.json"))
cfg["inputs"].update(init_encoding="chain_encoder", gp_init_encoding="motif39")
cfg["chain_encoder"] = dict(input_channels=4, channels=32, kernel=3, dilations=[1, 2, 4, 8], pooling="masked_mean_max", embedding=64, params_fno_w32_m12=119204)
cfg["tuning"].update(trials_per_class_family=6, final_epochs=600, epochs_per_trial=200)
cfg["parallel"] = "one independent process per family; no multiprocessing pool"; cfg["projected_hours"] = round(hours, 1); cfg["amendments"] = ["4", "4a"]
json.dump(cfg, open("configs/phase3.json", "w"), indent=2)
# 4) amendment 4a
txt = f"""# Amendment 4a: Phase 3 representation and budget (written {datetime.date.today()}, before step 3.3; only train and val used)
Supersedes Amendment 4 items 2 (encoding), 6/7 (budgets) where stated. All other items stand.

**Evidence (`results/phase3/tables/design_gap.csv`, one seed, 1000 epochs, val).** Mean val error: A motif39 small FNO {mean['A_motif_w32']:.1%}; B motif39 width 64 {mean['B_motif_w64']:.1%}; C chain encoder small FNO {mean['C_chain_w32']:.1%}. C train error 0.7 to 0.9%. A and B showed a large train/val gap (for example LFIM B: train 0.6%, val 13.6%).
Val of C per family: TFIM {c.loc['tfim','val_mean']:.1%}, LFIM {c.loc['lfim','val_mean']:.1%}, XXZ {c.loc['xxz','val_mean']:.1%}. Pairs above 5% on val for C: TFIM c_zz {c.loc['tfim','val_c_zz']:.1%}; LFIM m_z {c.loc['lfim','val_m_z']:.1%}, m_x {c.loc['lfim','val_m_x']:.1%}; XXZ c_zz {c.loc['xxz','val_c_zz']:.1%} (single seed, untuned; the bar is judged on test after tuning and 10 seeds).

1. **Encoding.** Rule: adopt C if at least 10% lower mean val error than A. Met ({1 - mean['C_chain_w32']/mean['A_motif_w32']:.0%} lower). Every neural model (FNO-P, FNO-D, FNO-Q, DeepONet) contains the chain encoder: input per site (bx, by, bz, mask), 4 dilated conv layers (dilations 1,2,4,8, 32 channels), masked mean and max pooling, trained end to end. The GP keeps the motif39 features, since a kernel cannot learn an encoder; this limits the GP baseline and is stated in Methods.
2. **Final training budget.** 600 epochs (was 300; 300 was underfit in the sanity runs). Tuning: 6 trials per (family, class), 200 epochs each (was 10), equal across classes. Dropout-rate selection at 200 epochs.
3. **Projection.** FNO-chain {f:.2f} s/epoch measured; DeepONet {d:.2f} s/epoch (timing table times 1.25); projected {hours:.1f} h including 1.5 h for the GP; limit 16 h. Training runs as one independent process per family.
4. **Sanity.** The 1000-epoch fit of C on 2,880 trajectories (train error 0.7 to 0.9%) supersedes the 100-trajectory sanity fit for the final encoding. Determinism of the chain model: relative difference {det:.1e} (limit 1e-4).
"""
open("00_admin/preregistration/10_amendment_4a.md", "w").write(txt)
open("00_admin/decision_memo/03_phase3_model_design.md", "a").write("\n## Update 4a\nChain encoder adopted for neural models, GP on motif39, 600 final epochs, 6 tuning trials. See 10_amendment_4a.md and results/phase3/tables/design_gap.csv.\n")
print("amendment 4a written")
