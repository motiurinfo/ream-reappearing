"""Figure 1: one real app. Selection rule: first KronoDroid confirmation test app (seed 500, LightGBM, file order) that is malware, detected in both
runs, with 4 of its top 10 reappearing (near the 45% average), 2 features kept (the average) and both kept features reappearing (the most common outcome;
the count is printed and must be given in the caption)."""
import os, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = "experiments/"; sys.path[:0] = [H + x for x in ("dev_v2", "followup_rerun", "confirm_rerun")]
import run_confirm as C, run_followup as R
from dev import prepare
A, B, y, f, grp = C.krono("confirm"); n = len(y); sd = 500; rng = np.random.default_rng(sd); parts = C.split(rng.permutation(n), rng, grp, n); m, S = prepare(A, B, y, parts, sd, "lgbm"); ca, t = S["ca"], S["te"]; te = parts[3]
sel = (1 - t["q"]) >= C.calibrate(1 - ca["q"], ~ca["good"], .1); cb = m.prob(B[te])[:, 1] > .5
ok = np.flatnonzero((y[te] == 1) & (t["cls"] == 1) & cb & (t["good"].sum(1) == 4) & (sel.sum(1) == 2)); ok = ok[np.argsort(te[ok])]; both = t["good"][ok][sel[ok]].reshape(-1, 2).all(1); print("both reappear in", both.sum(), "of", len(ok)); i = ok[both][0]; print(len(ok), "matching apps; kept features that reappear:", t["good"][i][sel[i]].sum(), "of 2 | over all matches:", t["good"][ok][sel[ok]].mean().round(3))
pa, pb = m.phi(A[te[[i]]], t["cls"][[i]])[0], m.phi(B[te[[i]]], t["cls"][[i]])[0]; ta, tb = np.argsort(-abs(pa), kind="stable")[:10], np.argsort(-abs(pb), kind="stable")[:10]; kept = set(ta[sel[i]])
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42}); INK, MUT, OK, NO = "#191919", "#666666", "#257de0", "#c4c4c4"; good = {j for j in ta if j in tb and np.sign(pa[j]) == np.sign(pb[j])}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=.95)); mx = max(abs(pa[ta]).max(), abs(pb[tb]).max()) * 1.12
for a, p, o, v, nm in ((ax[0], pa, ta, A, "Run A: real device (explained)"), (ax[1], pb, tb, B, "Run B: emulator (rerun)")):
    a.barh(range(10), p[o], color=[OK if j in good else NO for j in o], height=.66); a.invert_yaxis(); a.axvline(0, color=MUT, lw=.8); a.set_xlim(-mx, mx); a.set_title(nm, loc="left", fontsize=8.5, color=INK)
    a.set_yticks(range(10), [f[j] + ("  [kept]" if a is ax[0] and j in kept else "") for j in o]); a.tick_params(length=0, colors=MUT); a.spines[:].set_visible(False); a.set_xlabel("Contribution toward malware (log-odds)", color=MUT)
    for l, j in zip(a.get_yticklabels(), o): l.set_color(INK if j in good else MUT); l.set_fontweight("bold" if j in kept and a is ax[0] else "normal")
for e in ("pdf", "png"): fig.savefig("paper/figs/one_app_two_runs." + e, dpi=200, bbox_inches="tight")
