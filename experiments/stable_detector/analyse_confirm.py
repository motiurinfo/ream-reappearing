"""Judges the final test. See DECISION_RULE.md. Usage: analyse_confirm.py outdir"""
import sys, numpy as np, pandas as pd
d = pd.read_parquet(sys.argv[1] + "/apps.parquet"); M = ["LightGBM", "none", "rerun", "noise", "embed"]
d["acc"] = (d.accA.astype(float) + d.accB) / 2; d["bey"] = d.good - d.by_ch; d["err"] = (d.n - d.good) / d.n.clip(lower=1); d["none_"] = (d.n == 0).astype(float); d["apps"] = 1.
Q = ["acc", "listed", "re", "ch", "bey", "good", "err", "none_", "infl_top", "infl_all", "apps"]; d[Q] = d[Q].astype(float)
def stats(s):
    r, c = s["re"] / s["listed"], s["ch"] / s["listed"]; n = s["apps"]
    return dict(acc=s["acc"] / n, reappear=r, chance=c, above=(r - c) / (1 - c), good=s["good"] / n, beyond=s["bey"] / n, error=s["err"] / n, empty=s["none_"] / n, influence=s["infl_top"] / s["infl_all"])
S = pd.DataFrame(stats(d.groupby(["match", "seed"])[Q].sum())); T = S.groupby("match").mean().loc[M]; ns = d.seed.nunique(); pd.set_option("display.width", 200); print(T.round(3).to_string())
up, pi = np.unique(d.pkg, return_inverse=True); sd = np.sort(d.seed.unique()); W = np.random.default_rng(2026).multinomial(len(up), np.full(len(up), 1 / len(up)), 2000).astype(float); bt = {}
for m in M:                                                         # per draw: statistic in each seed, then mean over seeds, as in the table
    k = (d.match == m).values; z = []
    for s in sd:
        j = k & (d.seed == s).values; P = np.stack([np.bincount(pi[j], d[q].values[j], minlength=len(up)) for q in Q], 1); z.append(pd.DataFrame(stats(dict(zip(Q, (W @ P).T)))))
    bt[m] = sum(z) / len(z)
ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3)
a = S["above"].unstack("match"); b = S["beyond"].unstack("match"); gain = a["rerun"] - a["none"]; alt = max(("noise", "embed"), key=lambda m: T.above[m])
i2 = ci(bt["rerun"].above - bt["none"].above); i3 = ci(bt["rerun"].above - np.maximum(bt["noise"].above, bt["embed"].above)); i4 = ci(bt["rerun"].beyond / bt["none"].beyond); i5 = ci(bt["rerun"].beyond / bt["embed"].beyond)
dl, dn = 100 * (T.acc["rerun"] - T.acc["LightGBM"]), 100 * (T.acc["rerun"] - T.acc["none"]); s3 = T.above["rerun"] - T.above[alt]; s4 = T.beyond["rerun"] / T.beyond["none"]
R = dict(S1=dl >= -3 and dn >= -1, S2=gain.mean() >= .10 and (gain > 0).sum() >= np.ceil(.9 * ns), S3=s3 >= .05, S4=s4 >= 1.25 and T.error["rerun"] <= .10, S5=i2[0] > 0 and i3[0] > 0 and i4[0] > 1)
print(f"\nS1 accuracy vs LightGBM {dl:+.2f} {ci(100 * (bt['rerun'].acc - bt['LightGBM'].acc))}, vs none {dn:+.2f} {ci(100 * (bt['rerun'].acc - bt['none'].acc))}: {R['S1']}")
print(f"S2 agreement vs none {gain.mean():+.3f} {i2}, higher in {(gain > 0).sum()}/{ns}: {R['S2']}\nS3 vs {alt} {s3:+.3f} {i3}: {R['S3']}\nS4 features beyond chance {s4:.2f}x {i4}, error {T.error['rerun']:.3f}: {R['S4']}\nS5 intervals: {R['S5']}")
print(f"separate: features vs embed {T.beyond['rerun'] / T.beyond['embed']:.2f}x {i5}, higher in {(b['rerun'] > b['embed']).sum()}/{ns}: {'may be claimed' if i5[0] > 1 else 'may NOT be claimed'}")
print(f"reported: features vs LightGBM {T.beyond['rerun'] / T.beyond['LightGBM']:.2f}x {ci(bt['rerun'].beyond / bt['LightGBM'].beyond)}")
print("VERDICT:", "CONFIRMED" if all(R.values()) else "PARTLY" if R["S1"] and R["S2"] and i2[0] > 0 else "NOT CONFIRMED")
