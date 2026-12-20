"""Correlated-feature robustness check. See DECISION_RULE.md."""
import os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
seeds = range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])); part, out = sys.argv[3], sys.argv[4]
Ap, Bp, *_ = C.krono("pilot"); A, B, y, f, grp = C.krono(part); f = np.array(f); P = pd.DataFrame(np.r_[Ap, Bp]); d = len(f)
R_ = {k: np.nan_to_num(P.corr(k).to_numpy()) for k in ("pearson", "spearman")}
def greedy(M):
    keep = []
    for j in range(d):
        if all(abs(M[j, k]) < .8 for k in keep): keep.append(j)
    return np.isin(np.arange(d), keep)
KP, KS = greedy(R_["pearson"]), greedy(R_["spearman"])
for n, k in (("pearson", KP), ("spearman", KS)): print(n, "keeps", k.sum(), "of", d, "| drops:", ", ".join(f[~k]), flush=True)
SG = np.where(np.abs(R_["spearman"]) >= .8, np.sign(R_["spearman"]), 0); np.fill_diagonal(SG, 1)

def chance(a, b, det, sd, lenient):
    rng = np.random.default_rng(sd); tr, _, _, te = C.split(rng.permutation(len(y)), rng, grp, len(y)); m = R.DET[det](np.r_[a[tr], b[tr]], np.r_[y[tr], y[tr]], 2, sd)
    cls = (m.prob(a[te])[:, 1] > .5).astype(int); pa, pb = m.phi(a[te], cls), m.phi(b[te], cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :10]; g = lambda M: np.take_along_axis(M, top, 1)
    sh = np.arange(len(te))
    for c in (0, 1): i = np.flatnonzero(cls == c); sh[i] = rng.permutation(i)
    def rep(q, len_): 
        T = np.where(C.ranks(q) < 10, np.sign(q), 0)                       # sign of the rerun's top-10 features
        if not len_: return (g(T) == np.sign(g(pa))) & (g(T) != 0)
        s = np.sign(g(pa)); return np.stack([((T * SG[top[:, k]]) == s[:, [k]]).any(1) & (s[:, k] != 0) for k in range(10)], 1)
    r = {}
    for nm, L in (("", False), ("len_", True))[: 2 if lenient else 1]:
        x, z = rep(pb, L).mean(), rep(pb[sh], L).mean(); r.update({nm + "reappear": x, nm + "chance": z, nm + "above": (x - z) / (1 - z)})
    return r
O, Q = [], []; os.makedirs(out, exist_ok=True)
for sd in seeds:
    rnd = np.ones(d, bool); rnd[np.random.default_rng(sd + 77).choice(d, d - KP.sum(), replace=False)] = False
    for nm, k in (("all", np.ones(d, bool)), ("pearson", KP), ("spearman", KS), ("random", rnd)):
        a, b = A[:, k], B[:, k]
        for det in ("lgbm", "mlp"):
            o, _ = R.one(a, b, y, grp, sd, det); O += [dict(x, setting=nm, d=k.sum()) for x in o]; Q.append(dict(setting=nm, detector=det, seed=sd, **chance(a, b, det, sd, nm == "all")))
    print(sd, flush=True); pd.DataFrame(O).to_csv(out + "/select.csv", index=False); pd.DataFrame(Q).to_csv(out + "/chance.csv", index=False)
