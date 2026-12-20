"""Frozen version on new pilot seeds. Usage: frozen.py seed0 nseeds out.csv"""
from dev import *
CF = [("none", 0, 0), ("rerun", .3, 1), ("noise", .3, 1), ("embed", 10., 0)]
if __name__ == "__main__":
    A, B, y, f, grp = C.krono("pilot"); rows = []; s0, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    for sd in range(s0, s0 + ns):
        X = parts(A, B, y, grp, sd); a, b, t, g = X["tr"]; q = soft_labels(X, sd); rows.append(dict(seed=sd, match="LightGBM", **report(Made(R.DET["lgbm"](np.r_[a, b], np.r_[t, t], 2, sd)), X, sd)))
        for match, w, c in CF: rows.append(dict(seed=sd, match=match, **report(SNet(a, b, t, g, sd, match=None if match == "none" else match, w=w, centred=bool(c), pres=True, ref="made", width=(256, 128), drop=.3, soft=q, ens=5), X, sd)))
        print(sd, flush=True); pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); t = d.groupby("match", sort=False).mean(); print(t[["accA", "accB", "acc", "reappear", "chance", "above", "good", "beyond", "empty", "err", "influence"]].round(3).to_string())
    p = d.pivot(index="seed", columns="match", values="above"); gain = p["rerun"] - p["none"]
    print("D1", t.acc["rerun"] - t.acc["LightGBM"], "D2", t.acc["rerun"] - t.acc["none"], "D3", gain.mean(), (gain > 0).sum(), "D4", t.above["rerun"] - max(t.above["noise"], t.above["embed"]), "D5", t.beyond["rerun"] / t.beyond["none"])
