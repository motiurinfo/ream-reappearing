from dev import *
A, B, y, f, grp = C.krono("pilot"); rows = []; W = (256, 128)
CF = {"64-32": {}, "64-32 pres": dict(pres=True), "256-128": dict(width=W), "256-128 drop": dict(width=W, drop=.3), "256-128 drop pres": dict(width=W, drop=.3, pres=True), "256-128 drop pres soft": dict(width=W, drop=.3, pres=True, soft=1), "512-256-128 drop.3 pres": dict(width=(512, 256, 128), drop=.3, pres=True), "256-128 drop pres x5": dict(width=W, drop=.3, pres=True, ens=5), "256-128 drop pres soft x5": dict(width=W, drop=.3, pres=True, soft=1, ens=5)}
for sd in range(20, 25):
    X = parts(A, B, y, grp, sd); a, b, t, g = X["tr"]; q = soft_labels(X, sd); rows.append(dict(seed=sd, cfg="LightGBM", sec=0, **report(R.DET["lgbm"](np.r_[a, b], np.r_[t, t], 2, sd), X, sd, False)))
    for n, c in CF.items():
        c = dict(c); t0 = time.time()
        if "soft" in c: c["soft"] = q
        rows.append(dict(seed=sd, cfg=n, sec=time.time() - t0, **report(SNet(a, b, t, g, sd, **c), X, sd, False))); rows[-1]["sec"] = time.time() - t0
    print(sd, flush=True); pd.DataFrame(rows).to_csv("results/stable_detector/dev/stage1.csv", index=False)
pd.set_option("display.width", 220); print(pd.DataFrame(rows).groupby("cfg", sort=False).mean()[["val_accA", "val_accB", "val_acc", "val_reappear", "val_chance", "val_above", "val_top_active", "val_listed", "sec"]].round(3).to_string())
