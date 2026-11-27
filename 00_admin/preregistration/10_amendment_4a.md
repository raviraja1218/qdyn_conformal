# Amendment 4a: Phase 3 representation and budget (written 2026-11-27, before step 3.3; only train and val used)
Supersedes Amendment 4 items 2 (encoding), 6/7 (budgets) where stated. All other items stand.

**Evidence (`results/phase3/tables/design_gap.csv`, one seed, 1000 epochs, val).** Mean val error: A motif39 small FNO 10.6%; B motif39 width 64 9.5%; C chain encoder small FNO 3.7%. C train error 0.7 to 0.9%. A and B showed a large train/val gap (for example LFIM B: train 0.6%, val 13.6%).
Val of C per family: TFIM 2.3%, LFIM 5.6%, XXZ 3.2%. Pairs above 5% on val for C: TFIM c_zz 5.8%; LFIM m_z 9.4%, m_x 7.3%; XXZ c_zz 8.8% (single seed, untuned; the bar is judged on test after tuning and 10 seeds).

1. **Encoding.** Rule: adopt C if at least 10% lower mean val error than A. Met (65% lower). Every neural model (FNO-P, FNO-D, FNO-Q, DeepONet) contains the chain encoder: input per site (bx, by, bz, mask), 4 dilated conv layers (dilations 1,2,4,8, 32 channels), masked mean and max pooling, trained end to end. The GP keeps the motif39 features, since a kernel cannot learn an encoder; this limits the GP baseline and is stated in Methods.
2. **Final training budget.** 600 epochs (was 300; 300 was underfit in the sanity runs). Tuning: 6 trials per (family, class), 200 epochs each (was 10), equal across classes. Dropout-rate selection at 200 epochs.
3. **Projection.** FNO-chain 0.60 s/epoch measured; DeepONet 0.36 s/epoch (timing table times 1.25); projected 13.6 h including 1.5 h for the GP; limit 16 h. Training runs as one independent process per family.
4. **Sanity.** The 1000-epoch fit of C on 2,880 trajectories (train error 0.7 to 0.9%) supersedes the 100-trajectory sanity fit for the final encoding. Determinism of the chain model: relative difference 0.0e+00 (limit 1e-4).
