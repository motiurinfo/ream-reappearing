"""DESCRIPTIVE robustness check. Is the effect only systematic device/emulator difference?
Feature lists and the count correction are fitted on PILOT apps and applied to the confirmation apps."""
import os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
Ap, Bp, *_ = C.krono("pilot"); A, B, y, f, grp = C.krono("confirm"); f = np.array(f)
gap = np.abs((Ap > 0).mean(0) - (Bp > 0).mean(0))
def align(b, emu, real):      # quantile mapping, emulator -> real-device scale, mid-rank for ties
    s = np.sort(emu); u = (np.searchsorted(s, b, "left") + np.searchsorted(s, b, "right")) / 2 / len(s); return np.quantile(real, np.clip(u, 0, 1), method="nearest")
Bq = np.stack([align(B[:, j], Bp[:, j], Ap[:, j]) for j in range(B.shape[1])], 1)
k20, k05 = gap <= .20, gap <= .05; print("removed, presence gap > 20 points:", list(f[~k20])); print("removed, gap > 5 points:", (~k05).sum(), "of", len(f))
tot = f != "nr_syscalls"; cfg = {"all features": (A, B), "gap<=20pts": (A[:, k20 & tot], B[:, k20 & tot]), "gap<=5pts": (A[:, k05 & tot], B[:, k05 & tot]), "counts aligned": (A, Bq), "gap<=20 + aligned": (A[:, k20 & tot], Bq[:, k20 & tot])}
out = []
for nm, (a, b) in cfg.items():
    for det in ("lgbm", "mlp"):
        for sd in range(500, 505): o, c = R.one(a, b, y, grp, sd, det); out += [dict(x, setting=nm, d=a.shape[1]) for x in o]
    print(nm, flush=True)
o = pd.DataFrame(out); o.to_csv("results/breakdown/environment.csv", index=False)
print(o.drop_duplicates(["setting", "detector", "seed"]).groupby(["setting", "detector"])[["d", "accA", "accB", "flip", "replic", "synreplic"]].mean().round(3).to_string())
r = o[o.calib == "real"]; p = r.pivot_table(index=["setting", "detector"], columns="score", values="good"); q = r[r.score == "learned-nosyn"].groupby(["setting", "detector"])[["risk", "good", "empty", "act_risk"]].mean(); q["x logistic"] = p["learned-nosyn"] / p["logistic"]; q["jitter-0.3 calib error"] = o[o.calib == "jitter-0.3"].groupby(["setting", "detector"]).risk.mean(); print(q.round(3).to_string())
