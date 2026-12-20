"""Synthetic-only control. See DECISION_RULE.md. The reappearance predictor is trained and calibrated on real reruns or on noise.
Usage: python run_control.py {pilot|confirm} detector[,detector] seed_start n_seeds outdir"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
from sklearn.metrics import roc_auc_score
K, AL = 10, .1; NOISE = ["jitter-0.3", "jitter-1.0", "remove-20", "marginal-20"]

def one(A, B, y, groups, sd, kind):
    rng = np.random.default_rng(sd); n = len(y); ix = rng.permutation(n); tr, sc, ca, te = C.split(ix, rng, groups, n)
    m = R.DET[kind](np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]], 2, sd); S = {}
    for k, i in (("sc", sc), ("ca", ca), ("te", te)):
        P = m.prob(A[i]); cls = (P[:, 1] > .5).astype(int); pa = m.phi(A[i], cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]; g = lambda M: np.take_along_axis(M, top, 1)
        rep = lambda X: (lambda q: (g(C.ranks(q)) < K) & (np.sign(g(q)) == np.sign(g(pa))))(m.phi(X, cls)); ph = np.abs(g(pa))
        lab = {"real": rep(B[i])}
        if k != "te":
            X = A[i]; lab.update(zip(NOISE, (rep(C.jitter(X, rng, .3)), rep(C.jitter(X, rng, 1.)), rep(C.remove20(X, rng)), rep(C.marginal20(X, rng, A[tr])))))
        F = np.stack([top, g(A[i]), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (len(i), 1)), np.sign(g(pa)),
                      np.repeat(P[:, 1][:, None], K, 1), np.repeat((A[i] > 0).sum(1)[:, None], K, 1), m.gi[top]], -1)
        S[k] = dict(F=F, lab=lab, act=g(A[i]) > 0)
    fl = lambda F: F.reshape(-1, F.shape[-1]); T = S["te"]; good = T["lab"]["real"]; out = []
    def fit(F, l): return lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8), lgb.Dataset(F, l.astype(int), categorical_feature=[0]), 200)
    for src in ["real"] + NOISE + ["mixture"]:
        mix = NOISE if src == "mixture" else [src]; G = fit(np.concatenate([fl(S["sc"]["F"])] * len(mix)), np.concatenate([S["sc"]["lab"][q].ravel() for q in mix]))
        c, t = (G.predict(fl(S[k]["F"])).reshape(-1, K) for k in ("ca", "te"))
        for cal in (["real", src] if src != "real" else ["real"] + NOISE + ["mixture"]):
            q = NOISE if cal == "mixture" else [cal]      # mixture: every calibration app counted once per noise type
            lam = C.calibrate(np.concatenate([c] * len(q)), np.concatenate([~S["ca"]["lab"][z] for z in q]), AL); sel = t >= lam; N = sel.sum(1); l = (sel & ~good).sum(1) / np.maximum(N, 1); sa = sel & T["act"]
            out.append(dict(detector=kind, seed=sd, train=src, calib=cal, risk=l.mean(), explained=l[N > 0].mean() if (N > 0).any() else np.nan, size=N.mean(), good=(sel & good).sum(1).mean(),
                            empty=(N == 0).mean(), act_risk=(sa & ~good).sum() / max(sa.sum(), 1), auc=roc_auc_score(good.ravel(), t.ravel())))
    return out

if __name__ == "__main__":
    role, dets, s0, ns, outdir = sys.argv[1:]; A, B, y, f, grp = C.krono(role); assert len(y) == C.EXPECT["krono", role]; os.makedirs(outdir, exist_ok=True)
    for k in dets.split(","):
        O = []
        for sd in range(int(s0), int(s0) + int(ns)): t0 = time.time(); O += one(A, B, y, grp, sd, k); print(k, sd, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(O).to_csv(f"{outdir}/{k}.csv", index=False)
