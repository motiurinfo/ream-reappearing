"""Verdicts for DECISION_RULE.md. Usage: analyse.py dir"""
import pandas as pd, sys
pd.set_option("display.width", 200); g, b = (pd.read_csv(sys.argv[1] + f"/{x}.csv") for x in ("guarantee", "pairs")); V = {}
t = g.groupby(["det", "goal", "score"])[["accA", "accB", "reappear", "err", "expl", "good", "empty"]].mean(); t["P(expl>.1)"] = g.assign(x=g.expl > .1).groupby(["det", "goal", "score"]).x.mean(); print(t.round(3).to_string())
p = b.groupby(["det", "goal", "score", "pairs"])[["err", "expl", "good", "empty"]].mean(); print(p.round(3).to_string())
for d in ("lgbm", "mlp"):
    a, e = t.loc[(d, "average")], t.loc[(d, "explained")]; q = p.loc[(d, "average")]
    V[d] = {"E1": a.err["learned"] <= .10, "E2": e.expl["learned"] <= .10 and e["P(expl>.1)"]["learned"] <= .10, "E3": e["empty"]["learned"] <= .50 and e.good["learned"] >= 1.5 * e.good["logistic"],
            "P1": q.err[("learned", 500)] <= .10 and q.good[("learned", 500)] >= 1.25 * q.good[("logistic", 500)], "P2": q.good[("learned", 500)] >= .70 * q.good[("learned", 2000)]}; print(d, {k: bool(v) for k, v in V[d].items()})
ok = lambda k: all(V[d][k] for d in V); print("Guarantee:", "CONFIRMED" if ok("E1") and ok("E2") and ok("E3") else "VALID, LOW COVERAGE" if ok("E1") and ok("E2") else "NOT CONFIRMED"); print("500 pairs enough:", "YES" if ok("P1") and ok("P2") else "NO")
