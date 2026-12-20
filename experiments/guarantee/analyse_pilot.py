import pandas as pd, sys
pd.set_option("display.width", 220); d = sys.argv[1]; g = pd.read_csv(d + "/guarantee.csv"); k = ["train", "det", "goal", "score"]
t = g.groupby(k)[["accA", "accB", "reappear", "err", "expl", "good", "empty", "limit"]].mean()
t["P(err>.1)"] = g.assign(x=g.err > .1).groupby(k).x.mean(); t["P(expl>.1)"] = g.assign(x=g.expl > .1).groupby(k).x.mean(); t["none"] = g.limit.isna().groupby([g[c] for c in k]).mean(); print(t.round(3).to_string())
b = pd.read_csv(d + "/pairs.csv"); k = ["train", "det", "goal", "score", "pairs"]; t = b.groupby(k)[["err", "expl", "good", "empty"]].mean(); t["P(expl>.1)"] = b.assign(x=b.expl > .1).groupby(k).x.mean(); t["none"] = (b["empty"] == 1).groupby([b[c] for c in k]).mean()
print(t.round(3).to_string())
