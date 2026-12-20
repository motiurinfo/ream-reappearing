from dev import *
A, B, y, f, grp = C.krono("pilot"); rows = []; BASE = dict(width=(256, 128), drop=.3, soft=1)
CF = [("none", 0, p, r) for p in (True, False) for r in ("empty", "mean")] + [("rerun", w, p, "empty") for p in (True, False) for w in (.03, .1, .3, 1.)] + [("rerun", w, False, "mean") for w in (.1, .3, 1.)] + [("noise", w, False, "empty") for w in (.1, .3, 1.)] + [("embed", w, False, "empty") for w in (.3, 1., 3.)]
for sd in range(20, 25):
    X = parts(A, B, y, grp, sd); a, b, t, g = X["tr"]; q = soft_labels(X, sd)
    for match, w, p, r in CF:
        t0 = time.time(); m = SNet(a, b, t, g, sd, match=None if match == "none" else match, w=w, pres=p, ref=r, **{**BASE, "soft": q}); rows.append(dict(seed=sd, match=match, w=w, pres=p, ref=r, **report(m, X, sd, True), sec=time.time() - t0))
    print(sd, flush=True); pd.DataFrame(rows).to_csv("results/stable_detector/dev/stage2.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(pd.DataFrame(rows).groupby(["ref", "pres", "match", "w"], sort=False).mean()[["val_acc", "val_reappear", "val_chance", "val_above", "val_top_active", "good", "beyond", "beyond_act", "empty", "err", "influence", "sec"]].round(3).to_string())
