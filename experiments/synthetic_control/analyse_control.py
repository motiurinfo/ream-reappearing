"""Applies DECISION_RULE.md. Usage: python analyse_control.py resultsdir"""
import os, sys
import pandas as pd
SRC = ["jitter-0.3", "jitter-1.0", "remove-20", "marginal-20", "mixture"]; V = {}
for k in ("lgbm", "mlp", "rf"):
    f = f"{sys.argv[1]}/{k}.csv"
    if not os.path.exists(f): continue
    o = pd.read_csv(f); n = o.seed.nunique(); get = lambda t, c: o[(o.train == t) & (o.calib == c)].set_index("seed"); real = get("real", "real"); R = []
    for s in SRC:
        a, b = get(s, s), get(s, "real"); ratio = real.good.mean() / b.good.mean(); w = int((real.good > b.good).sum())
        R.append(dict(source=s, error=a.risk.mean(), min=a.risk.min(), S1=a.risk.mean() >= .20 and a.risk.min() > .10, real_adv=ratio, wins=w, S2=ratio >= 1.25 and w >= .9 * n))
    R = pd.DataFrame(R); both = (R.S1 & R.S2).sum(); V[k] = "SUPPORTED" if both == 5 else "PARTLY" if both else "REJECTED"
    print(f"\n=== {k}{' (reported only)' if k == 'rf' else ''}, {n} seeds: {V[k]}\n{R.round(3).to_string(index=False)}")
    print(o.groupby(["train", "calib"])[["risk", "explained", "size", "good", "empty", "act_risk", "auc"]].mean().round(3).to_string())
v = [V[k] for k in ("lgbm", "mlp")]
print("\nVERDICT:", "SUPPORTED" if v == ["SUPPORTED"] * 2 else "REJECTED" if v == ["REJECTED"] * 2 else "PARTLY", V)
