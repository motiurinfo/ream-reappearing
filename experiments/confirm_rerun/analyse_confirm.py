"""Applies DECISION_RULE.md to the confirmation results. Usage: python analyse_confirm.py resultsdir"""
import glob, sys
import pandas as pd
o = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1] + "/*_*.csv"))])
PRIM, SIMPLE = "learned-nosyn", ["magnitude", "synthetic", "feat-rate", "rate*mag"]
def h1(d):
    r = d[d.calib == "real"]; piv = r.pivot(index="seed", columns="score", values="good"); cmp_ = piv[SIMPLE].mean().idxmax()
    p = r[r.score == PRIM].set_index("seed"); ratio = p.good.mean() / piv[cmp_].mean(); wins = int((piv[PRIM] > piv[cmp_]).sum()); n = len(p)
    C = dict(C1=p.risk.mean() <= .10 and p.risk.max() <= .13, C2=ratio >= 1.25 and wins >= .9 * n,
             C3=p.good.mean() >= 1 and p["empty"].mean() <= .10, C4=p.act_risk.mean() <= .12)
    return C, dict(seeds=n, risk=p.risk.mean(), risk_max=p.risk.max(), comparator=cmp_, ratio=ratio, wins=wins, good=p.good.mean(),
                   empty=p["empty"].mean(), act_risk=p.act_risk.mean(), risk_correct=p.risk_correct.mean(), risk_nonempty=p.risk_nonempty.mean())
fmt = lambda q: {k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()}
passed = {}
for ds in ("krono", "cccs"):
    d = o[(o.dataset == ds) & (o.variant == "main") & (o.alpha == .1)]; C, q = h1(d); passed[ds] = all(C.values())
    print(f"\n=== {ds} MAIN ===\n", {k: bool(v) for k, v in C.items()}, "PASS" if passed[ds] else "FAIL"); print(fmt(q))
    print(d.drop_duplicates("seed")[["accA", "accB", "flip", "replic", "replic_active", "synreplic"]].mean().round(3).to_dict())
    print(d.groupby(["calib", "score"])[["auc", "risk", "size", "good", "empty", "act_risk", "act_good"]].mean().round(3).to_string())
    print("per seed\n", d[(d.calib == "real") & (d.score == PRIM)][["seed", "risk", "size", "good", "empty", "act_risk"]].round(3).to_string(index=False))
print("\nH1 VERDICT:", {2: "CONFIRMED", 1: "PARTIAL", 0: "REJECTED"}[sum(passed.values())], passed)
d = o[(o.dataset == "krono") & (o.variant == "main") & (o.alpha == .1) & (o.calib != "real")].groupby("calib").risk.agg(["mean", "min", "max"])
d["misleads"] = (d["mean"] >= .20) & (d["min"] > .10); assert len(d) == 4; print("\n", d.round(3).to_string())
print("H2 VERDICT:", "SUPPORTED" if d.misleads.all() else "LIMITED" if d.misleads.any() else "REJECTED")
print("\n=== SECONDARY (cannot change a verdict) ===")
for (ds, v, al), d in o.groupby(["dataset", "variant", "alpha"]):
    if v == "main" and al == .1: continue
    print(ds, v, "alpha", al, fmt(h1(d)[1]))
