"""Applies DECISION_RULE.md. Usage: python analyse_sealed.py resultsdir"""
import os, sys
import numpy as np, pandas as pd
R = sys.argv[1]; SIMPLE = ["logistic", "feat-rate", "rate*mag", "magnitude"]; T1, T2 = {}, {}
for k in ("lgbm", "mlp", "rf"):
    if not os.path.exists(f"{R}/{k}_select.csv"): continue
    o = pd.read_csv(f"{R}/{k}_select.csv"); a, f = (o[o.method == m].set_index("seed") for m in ("learned", "fixed")); n = len(a); em = a["empty"].mean(); good = a["good"].mean()
    lower = int((a.risk < f.risk).sum())
    A1 = a.risk.mean() <= .10 and a.risk.max() <= .13; A2 = f.risk.mean() > .10 and lower >= .9 * n; A3 = a.worst_fifth.mean() <= .15
    v = "NOT NEEDED" if f.risk.mean() <= .10 else "FAIL" if not (A1 and A2 and A3 and good >= 1) or em > .40 else "PASS" if em <= .20 else "PASS WITH LOWER COVERAGE"
    g = o.pivot(index="seed", columns="method", values="good"); c = g[SIMPLE].mean().idxmax(); ratio = g.learned.mean() / g[c].mean(); wins = int((g.learned > g[c]).sum()); t2 = ratio >= 1.25 and wins >= .9 * n
    print(f"\n=== {k}{' (reported only)' if k == 'rf' else ''} === seeds {n}, accuracy on stream {a.acc.mean():.3f}, top-10 reappearing {a.replic.mean():.3f}")
    print(f" A1 {A1}: adaptive {a.risk.mean():.3f}, max {a.risk.max():.3f}\n A2 {A2}: fixed {f.risk.mean():.3f}, adaptive lower in {lower}/{n}\n A3 {A3}: worst fifth {a.worst_fifth.mean():.3f} (fixed {f.worst_fifth.mean():.3f})\n A4 {good >= 1 and em <= .20}: good {good:.2f}, empty {em:.3f}")
    print(f" T1: {v}\n T2: {bool(t2)} vs {c} {ratio:.2f}x, ahead {wins}/{n}\n active-feature error {a.act_risk.mean():.3f} -> {'may be claimed' if a.act_risk.mean() <= .12 else 'NOT controlled, must be stated'}")
    z = np.load(f"{R}/{k}_loss.npz"); u, gi = np.unique(z["package"], return_inverse=True); rng = np.random.default_rng(0)
    for nm in ("adaptive", "fixed"):
        L = z[nm]; ok = ~np.isnan(L).all(0); l = np.nanmean(L[:, ok], 0); s = np.bincount(gi[ok], l, len(u)); w = np.bincount(gi[ok], minlength=len(u))
        b = [s[i].sum() / w[i].sum() for i in (rng.integers(len(u), size=len(u)) for _ in range(2000))]; print(f" {nm} 95% package interval {np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}")
    print(o.groupby("method")[["risk", "worst_fifth", "good", "size", "empty", "act_risk", "risk_malware", "risk_benign", "risk_correct"]].mean().round(3).to_string())
    y = [str(x) for x in range(2014, 2021)]; print(pd.DataFrame({f"{w} {q}": [d[f"{q}_{x}"].mean() for x in y] for w, d in (("adaptive", a), ("fixed", f)) for q in ("risk", "empty")}, index=y).T.round(3).to_string())
    q = pd.read_csv(f"{R}/{k}_correct.csv").groupby("run").mean(numeric_only=True); print(" kept vs random / top / dropped:", {r: (round(q.kept[r] / q.random[r], 2), round(q.kept[r] / q.topshap[r], 2), round(q.kept_full[r] / q.dropped_full[r], 2)) for r in "AB"})
    print(" per seed adaptive", a.risk.round(3).tolist(), "fixed", f.risk.round(3).tolist(), "empty", a["empty"].round(2).tolist())
    if k != "rf": T1[k] = v.startswith("PASS"); T2[k] = bool(t2)
print("\nT1 VERDICT:", {2: "CONFIRMED", 1: "PARTIAL", 0: "REJECTED"}[sum(T1.values())], T1, "\nT2 VERDICT:", {2: "BOTH DETECTORS", 1: "ONE DETECTOR", 0: "NEITHER"}[sum(T2.values())], T2)
