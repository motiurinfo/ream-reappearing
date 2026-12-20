"""Applies DECISION_RULE.md. Usage: python analyse_followup.py resultsdir"""
import os, sys
import pandas as pd
R = sys.argv[1]; SIMPLE = ["magnitude", "synthetic", "feat-rate", "rate*mag", "logistic"]
def load(ds, k, w):
    f = f"{R}/{ds}_{k}_{w}.csv"; return pd.read_csv(f) if os.path.exists(f) else None
def select(o):
    r = o[o.calib == "real"]; g = r.pivot(index="seed", columns="score", values="good"); c = g[SIMPLE].mean().idxmax()
    p = r[r.score == "learned-nosyn"]; n = len(p); ratio = g["learned-nosyn"].mean() / g[c].mean(); wins = int((g["learned-nosyn"] > g[c]).sum()); em = p["empty"].mean()
    c1 = p.risk.mean() <= .10 and p.risk.max() <= .13; c2 = ratio >= 1.25 and wins >= .9 * n; c3a = p.good.mean() >= 1; c4 = p.act_risk.mean() <= .12
    v = "DOES NOT CARRY OVER" if not (c1 and c2 and c3a and c4) or em > .30 else "CARRIES OVER" if em <= .10 else "CARRIES OVER WITH LOWER COVERAGE"
    print(f" C1 {c1} C2 {c2} C3 {c3a and em <= .10} C4 {c4} | risk {p.risk.mean():.3f} max {p.risk.max():.3f} | vs {c} {ratio:.2f}x wins {wins}/{n} | good {p.good.mean():.2f} empty {em:.3f} | active risk {p.act_risk.mean():.3f}")
    s = o[o.calib != "real"].groupby("calib").risk.agg(["mean", "min", "max"]); s["misleads"] = (s["mean"] >= .20) & (s["min"] > .10)
    h = "SUPPORTED" if s.misleads.all() else "LIMITED" if s.misleads.any() else "REJECTED"; return v, h, s
def correct(f):
    f = f.set_index("seed"); a, b = f[f.run == "A"], f[f.run == "B"]; m = lambda x, p, q: x[p].mean() / x[q].mean()
    ra, rb, tb, db = a.kept / a.random, b.kept / b.random, b.kept / b.topshap, b.kept_full / b.dropped_full
    C = dict(F1=m(a, "kept", "random") >= 3 and m(b, "kept", "random") >= 3 and min(ra.min(), rb.min()) >= 2,
             F2=m(b, "kept", "topshap") >= 1 and tb.min() >= .90, F3=m(a, "kept", "topshap") >= .5, F4=m(b, "kept_full", "dropped_full") >= 1.5 and db.min() > 1)
    print(" ", {k: bool(v) for k, v in C.items()}, f"| vs random A {m(a,'kept','random'):.2f}x B {m(b,'kept','random'):.2f}x min {min(ra.min(), rb.min()):.2f} | vs top-attribution rerun {m(b,'kept','topshap'):.3f}x min {tb.min():.3f} | same run {m(a,'kept','topshap'):.3f}x | vs dropped rerun {m(b,'kept_full','dropped_full'):.2f}x min {db.min():.2f}, full sets {b.full.mean():.2f}")
    return all(C.values())
ok = {}
for ds in ("krono", "cccs"):
    for k in ("mlp", "lgbm", "rf"):
        o, f = load(ds, k, "select"), load(ds, k, "correct")
        if o is None: continue
        dec = "" if ds == "krono" and k != "rf" else " (reported only)"
        print(f"\n=== {ds} {k}{dec} === seeds {o.seed.nunique()}", o[["accA", "accB", "flip", "replic", "synreplic"]].mean().round(3).to_dict())
        v, h, s = select(o); print(s.round(3).to_string()); c = correct(f)
        if ds == "krono" and k == "mlp": print("TEST 1 VERDICT:", v, "\nSYNTHETIC, MLP VERDICT:", h)
        else: print(" selection by the same rule, not a verdict:", v, "/", h)
        if ds == "krono" and k != "rf": ok[k] = c; print("TEST 2", k, "SUPPORTED" if c else "NOT SUPPORTED")
        print(o.groupby(["calib", "score"])[["auc", "risk", "size", "good", "empty", "act_risk"]].mean().round(3).to_string())
print("\nTEST 2 OVERALL:", {2: "BOTH DETECTORS", 1: "ONE DETECTOR", 0: "NEITHER"}[sum(ok.values())], ok)
