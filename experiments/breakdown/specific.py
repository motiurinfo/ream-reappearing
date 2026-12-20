"""DESCRIPTIVE. Are the features the method keeps specific to the app, or generic? Chance = rerun of another test app, same predicted class."""
import os, sys
import numpy as np, pandas as pd, lightgbm as lgb
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../dev_v2", H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
from dev import prepare
A, B, y, f, grp = C.krono("confirm"); f = np.array(f); out = []; names = []
for det in ("lgbm", "mlp"):
    for sd in range(500, 505):
        rng = np.random.default_rng(sd); n = len(y); parts = C.split(rng.permutation(n), rng, grp, n); m, S = prepare(A, B, y, parts, sd, det); ca, T = S["ca"], S["te"]; te = parts[3]
        sel = (1 - T["q"]) >= C.calibrate(1 - ca["q"], ~ca["good"], .1); cls, top = T["cls"], T["top"]; g = lambda M: np.take_along_axis(M, top, 1); pa, pb = m.phi(A[te], cls), m.phi(B[te], cls)
        z = np.zeros(sel.shape)
        for _ in range(20):
            sh = np.arange(len(te))
            for c in (0, 1): i = np.flatnonzero(cls == c); sh[i] = rng.permutation(i)
            q = pb[sh]; z += (g(C.ranks(q)) < 10) & (np.sign(g(q)) == np.sign(g(pa)))
        z /= 20; act = T["act"]; r = T["good"]
        # how varied are the lists: share of app pairs (same class) with the same kept list; most common kept features
        key = np.array(["".join(map(str, sorted(t[s]))) for t, s in zip(top, sel)]); fr = [pd.Series(key[(cls == c) & sel.any(1)]).value_counts(normalize=True) for c in (0, 1)]
        out.append(dict(det=det, seed=sd, kept=r[sel].mean(), kept_chance=z[sel].mean(), dropped=r[~sel].mean(), dropped_chance=z[~sel].mean(), kept_active=r[sel & act].mean(), kept_active_chance=z[sel & act].mean(), active_share=act[sel].mean(),
                        lists=np.mean([(x ** 2).sum() for x in fr]), top_list=np.mean([x.iloc[0] for x in fr]), n_lists=np.mean([len(x) for x in fr]), kept_low_chance=(z[sel] < .5).mean()))
        names.append(pd.Series(f[top[sel]]).value_counts(normalize=True).rename(det))
o = pd.DataFrame(out); o.to_csv("results/breakdown/specific.csv", index=False); print(o.groupby("det").mean().drop(columns="seed").round(3).T.to_string())
N = pd.concat(names, axis=1).fillna(0).T.groupby(level=0).mean().T; print(N.assign(m=N.mean(axis=1)).sort_values("m", ascending=False).head(12).round(3).to_string())
