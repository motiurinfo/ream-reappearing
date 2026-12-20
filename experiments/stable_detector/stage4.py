from dev import *
A, B, y, f, grp = C.krono("pilot"); rows = []
CF = [("none", 0, 0), ("rerun", .03, 1), ("rerun", .1, 1), ("rerun", .3, 1), ("noise", .3, 1), ("embed", 3., 0), ("embed", 10., 0)]
for sd in range(20, 25):
    X = parts(A, B, y, grp, sd); a, b, t, g = X["tr"]; q = soft_labels(X, sd); rows.append(dict(seed=sd, match="LightGBM", w=0, cen=0, **report(Made(R.DET["lgbm"](np.r_[a, b], np.r_[t, t], 2, sd)), X, sd)))
    for match, w, c in CF:
        t0 = time.time(); m = SNet(a, b, t, g, sd, match=None if match == "none" else match, w=w, centred=bool(c), pres=True, ref="made", width=(256, 128), drop=.3, soft=q, ens=5)
        rows.append(dict(seed=sd, match=match, w=w, cen=c, **report(m, X, sd), sec=time.time() - t0))
    print(sd, flush=True); pd.DataFrame(rows).to_csv("results/stable_detector/dev/stage4.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(pd.DataFrame(rows).groupby(["match", "cen", "w"], sort=False).mean()[["val_acc", "acc", "val_reappear", "val_chance", "val_above", "good", "beyond", "empty", "err", "influence", "sec"]].round(3).to_string())
