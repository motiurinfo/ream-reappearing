import sys, pandas as pd
p = sys.argv[1]; o = pd.read_csv(p + "/select.csv"); q = pd.read_csv(p + "/chance.csv"); ix = ["setting", "detector"]
u = o.drop_duplicates(ix + ["seed"]).groupby(ix)[["d", "accA", "accB", "flip", "replic", "synreplic"]].mean()
m = o[(o.calib == "real")].groupby(ix + ["score"])[["risk", "good", "empty", "act_risk"]].mean()
r = m.xs("learned-nosyn", level=2).copy(); r["x_logistic"] = r.good / m.xs("logistic", level=2).good; r["jit_err"] = o[o.calib == "jitter-0.3"].groupby(ix).risk.mean()
r["max_risk"] = o[(o.calib == "real") & (o.score == "learned-nosyn")].groupby(ix).risk.max()
t = u.join(r); t["R1"] = (t.replic <= .60) & (t.synreplic - t.replic >= .20); t["R2"] = t.jit_err > .20; t["R3"] = t.risk <= .10; t["R4"] = t.x_logistic >= 1.5
print("seeds", o.seed.nunique()); print(t.round(3).T.to_string()); print(q.groupby(ix).mean().drop(columns="seed").round(3).T.to_string())
z = t.loc["pearson"][["R1", "R2", "R3", "R4"]].all(); print(z.to_dict(), "VERDICT:", "ROBUST" if z.all() else "PARTLY" if z.R1 else "NOT ROBUST")
