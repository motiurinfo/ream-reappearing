"""DESCRIPTIVE. Reappearance vs a chance level: the rerun of another test app with the same predicted class. Also active features only,
and random feature removal of the same size as the strict filter."""
import os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
Ap, Bp, *_ = C.krono("pilot"); A, B, y, f, grp = C.krono("confirm"); f = np.array(f); gap = np.abs((Ap > 0).mean(0) - (Bp > 0).mean(0)); tot = f != "nr_syscalls"
K20, K05 = (gap <= .2) & tot, (gap <= .05) & tot; print("strict filter drops:", list(f[(gap > .05)]).__len__(), "| kept calls used by <5% of apps:", ((Ap[:, K05] > 0).mean(0) < .05).sum(), "of", K05.sum(), "| same in all features:", ((Ap > 0).mean(0) < .05).sum(), "of 90")
out = []
for sd in range(500, 505):
    rr = np.random.default_rng(sd + 9); rnd = np.zeros(90, bool); rnd[rr.choice(np.flatnonzero(tot), K05.sum(), replace=False)] = True
    for nm, k in (("all", np.ones(90, bool)), ("gap<=20", K20), ("gap<=5", K05), ("random, same size", rnd)):
        a, b = A[:, k], B[:, k]
        for det in ("lgbm", "mlp"):
            rng = np.random.default_rng(sd); tr, sc, ca, te = C.split(rng.permutation(len(y)), rng, grp, len(y)); m = R.DET[det](np.r_[a[tr], b[tr]], np.r_[y[tr], y[tr]], 2, sd)
            cls = (m.prob(a[te])[:, 1] > .5).astype(int); pa, pb = m.phi(a[te], cls), m.phi(b[te], cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :10]; g = lambda M: np.take_along_axis(M, top, 1)
            sh = np.arange(len(te))
            for c in (0, 1): i = np.flatnonzero(cls == c); sh[i] = np.roll(rng.permutation(i), 0)
            rep = lambda q: (g(C.ranks(q)) < 10) & (np.sign(g(q)) == np.sign(g(pa))); r, z, act = rep(pb), rep(pb[sh]), g(a[te]) > 0
            out.append(dict(setting=nm, det=det, seed=sd, reappear=r.mean(), chance=z.mean(), above=(r.mean() - z.mean()) / (1 - z.mean()), active=r[act].mean(), active_chance=z[act].mean(), active_share=act.mean()))
o = pd.DataFrame(out); o.to_csv("results/breakdown/chance.csv", index=False); print(o.groupby(["setting", "det"]).mean().drop(columns="seed").round(3).to_string())
