from dev import *
A, B, y, f, grp = C.krono("pilot"); rows = []
CF = [("none", 0, 0)] + [("rerun", w, c) for c in (0, 1) for w in (.1, .3, 1.)] + [("noise", w, c) for c in (0, 1) for w in (.3, 1.)] + [("embed", w, 0) for w in (1., 3.)]
for sd in range(20, 25):
    X = parts(A, B, y, grp, sd); a, b, t, g = X["tr"]; q = soft_labels(X, sd); rows.append(dict(seed=sd, match="LightGBM", w=0, cen=0, **report(Made(R.DET["lgbm"](np.r_[a, b], np.r_[t, t], 2, sd)), X, sd)))
    for match, w, c in CF:
        t0 = time.time(); m = SNet(a, b, t, g, sd, match=None if match == "none" else match, w=w, centred=bool(c), pres=True, ref="made", width=(256, 128), drop=.3, soft=q)
        if sd == 20 and match == "none": i = X["te"][0][:500]; assert np.allclose(m.phi(i, None)[i == 0], 0); assert ((m.phi(i, None) != 0) & (i > 0)).sum() > .9 * (i > 0).sum()
        rows.append(dict(seed=sd, match=match, w=w, cen=c, **report(m, X, sd), sec=time.time() - t0))
    print(sd, flush=True); pd.DataFrame(rows).to_csv("results/stable_detector/dev/stage3.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(pd.DataFrame(rows).groupby(["match", "cen", "w"], sort=False).mean()[["val_acc", "val_reappear", "val_chance", "val_above", "val_top_active", "good", "beyond", "empty", "err", "influence", "sec"]].round(3).to_string())
