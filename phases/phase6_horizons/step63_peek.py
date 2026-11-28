import pandas as pd
pd.set_option("display.width", 220)
sm = pd.read_csv("results/phase6/tables/crc_summary.csv")
V = ["test_id", "S1", "S2", "S3", "S4a"]
for a in (0.1, 0.05):
    x = sm[(sm.alpha == a) & (sm.family != "tfim")]
    print(f"\n=== alpha={a}: risk ===")
    print(x.pivot_table(index=["family", "signal"], columns="view", values="risk_mean").round(3)[["test_id", "S1", "S2", "S2N18", "S3", "S4a", "S4b"]].to_string())
x = sm[(sm.alpha == 0.1) & (sm.family != "tfim")]
for col in ("at_or_before", "ratio_unc", "zero_oracle"):
    print(f"\n=== alpha=0.1: {col} ===")
    print(x.pivot_table(index=["family", "signal"], columns="view", values=col).round(3)[V].to_string())
print("\n=== lambda (seed mean) on test_id ===")
print(x[x.view == "test_id"][["family", "signal", "lam_mean", "risk_min", "risk_max"]].round(4).to_string(index=False))
