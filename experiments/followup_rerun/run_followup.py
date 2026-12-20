"""Second-detector and correctness tests. See DECISION_RULE.md.
Usage: python run_followup.py {pilot|confirm} dataset detector[,detector] seed_start n_seeds outdir"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "confirm_rerun"))
from run_confirm import krono, cccs, ranks, calibrate, jitter, remove20, marginal20, split, phi_of, EXPECT, K

class Trees:
    def __init__(s, X, y, nc, sd, rf=False):
        s.nc = nc; p = dict(objective="binary" if nc == 2 else "multiclass", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8)
        if nc > 2: p["num_class"] = nc
        if rf: p.update(boosting="rf", num_leaves=255, min_data_in_leaf=5, bagging_freq=1, bagging_fraction=.632, feature_fraction_bynode=.3)
        s.m = lgb.train(p, lgb.Dataset(X, y), 200 if nc == 2 else 60)
        g = s.m.feature_importance("gain"); s.gi = g / g.sum()
    def prob(s, X):
        p = s.m.predict(X); return np.stack([1 - p, p], 1) if s.nc == 2 else p
    def phi(s, X, cls): return phi_of(s.m, X, cls, s.nc)      # binary: toward malware

class Net:
    """ReLU network on log1p + z-scored inputs, explained by Integrated Gradients from the training mean."""
    def __init__(s, X, y, nc, sd):
        s.nc = nc; L = np.log1p(X); s.mu, s.sd = L.mean(0), L.std(0) + 1e-9
        s.m = MLPClassifier((64, 32), early_stopping=True, n_iter_no_change=8, max_iter=100, batch_size=256, random_state=sd).fit(s.z(X), y)
        i = np.random.default_rng(sd).choice(len(X), min(2000, len(X)), replace=False)
        g = np.abs(s.phi(X[i], s.prob(X[i]).argmax(1))).mean(0); s.gi = g / g.sum()
    def z(s, X): return np.clip((np.log1p(X) - s.mu) / s.sd, -10, 10)
    def prob(s, X):
        p = s.m.predict_proba(s.z(X)); return p
    def out(s, Z, cls):
        for W, b in zip(s.m.coefs_[:-1], s.m.intercepts_[:-1]): Z = np.maximum(Z @ W + b, 0)
        Z = Z @ s.m.coefs_[-1] + s.m.intercepts_[-1]; return Z[:, 0] if s.nc == 2 else Z[np.arange(len(Z)), cls]
    def phi(s, X, cls, steps=32):
        Z = s.z(X); tot = np.zeros_like(Z); W, b = s.m.coefs_, s.m.intercepts_
        for a in (np.arange(steps) + .5) / steps:
            h, masks = Z * a, []
            for w, c in zip(W[:-1], b[:-1]): h = h @ w + c; masks.append(h > 0); h = np.maximum(h, 0)
            g = np.tile(W[-1][:, 0], (len(Z), 1)) if s.nc == 2 else W[-1].T[cls]
            for w, k in zip(W[:-1][::-1], masks[::-1]): g = (g * k) @ w.T
            tot += g
        return Z * tot / steps

DET = {"lgbm": Trees, "rf": lambda *a: Trees(*a, rf=True), "mlp": Net}

def logodds(m, X, cls):
    p = np.clip(m.prob(X)[np.arange(len(X)), cls], 1e-9, 1 - 1e-9); return np.log(p) - np.log1p(-p)

def effects(m, X, cls, masks, donors, rng, draws=10):
    """|mean change in log-odds of the predicted class| when a feature set is replaced by a random training app's values."""
    base = logodds(m, X, cls); tot = {k: 0. for k in masks}
    for _ in range(draws):
        d = donors[rng.integers(len(donors), size=len(X))]
        for k, M in masks.items(): tot[k] = tot[k] + base - logodds(m, np.where(M, d, X), cls)
    return {k: np.abs(v / draws) for k, v in tot.items()}

def mask_of(cols, pick, d):
    M = np.zeros((len(cols), d), bool); np.put_along_axis(M, cols, pick, 1); return M

def random_match(X, top, kept_mask, rng):
    """Same number of features from outside the top 10, matching the kept set's active/inactive mix where possible."""
    M = np.zeros_like(kept_mask); act = X > 0
    for i in range(len(X)):
        out = np.setdiff1d(np.arange(X.shape[1]), top[i]); out = rng.permutation(out); a, b = out[act[i, out]], out[~act[i, out]]
        n = kept_mask[i].sum(); na = (kept_mask[i] & act[i]).sum(); pick = np.r_[a[:na], b[:n - na]]
        if len(pick) < n: pick = np.r_[pick, np.setdiff1d(out, pick)[:n - len(pick)]]
        M[i, pick] = True
    return M

def one(A, B, y, groups, sd, kind):
    nc = len(np.unique(y)); n = len(y); d = A.shape[1]; rng = np.random.default_rng(sd); ix = rng.permutation(n)
    tr, sc, ca, te = split(ix, rng, groups, n); m = DET[kind](np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]], nc, sd); S = {}
    for k, i in (("sc", sc), ("ca", ca), ("te", te)):
        P = m.prob(A[i]); cls = P.argmax(1) if nc > 2 else (P[:, 1] > .5).astype(int); Q = m.prob(B[i]); cb = Q.argmax(1)
        pa = m.phi(A[i], cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]; g = lambda M: np.take_along_axis(M, top, 1)
        rep = lambda X: (lambda q: (g(ranks(q)) < K) & (np.sign(g(q)) == np.sign(g(pa))))(m.phi(X, cls))
        syn = np.mean([rep(jitter(A[i], rng, .3)) for _ in range(10)], 0); noise = {"jitter-0.3": rep(jitter(A[i], rng, .3))}
        if k == "ca":
            noise.update({"jitter-1.0": rep(jitter(A[i], rng, 1.)), "remove-20": rep(remove20(A[i], rng)), "marginal-20": rep(marginal20(A[i], rng, A[tr]))})
        ph = np.abs(g(pa)); conf = P[:, 1] if nc == 2 else P.max(1)
        F = np.stack([top, g(A[i]), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (len(i), 1)), np.sign(g(pa)),
                      np.repeat(conf[:, None], K, 1), np.repeat((A[i] > 0).sum(1)[:, None], K, 1), m.gi[top]], -1)
        S[k] = dict(F=F, good=rep(B[i]), noise=noise, top=top, ph=ph, syn=syn + 1e-6 * ph, act=g(A[i]) > 0, ok=cls == y[i], cls=cls, flip=(cls != cb).mean(), accb=(cb == y[i]).mean())
    s = S["sc"]; flat = lambda F: F.reshape(-1, F.shape[-1]); lab = s["good"].ravel().astype(int)
    G = lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8), lgb.Dataset(flat(s["F"]), lab, categorical_feature=[0]), 200)
    fr = np.array([s["good"][s["top"] == j].mean() if (s["top"] == j).sum() > 5 else .5 for j in range(d)])
    lrf = lambda q: np.stack([fr[q["top"]].ravel(), np.log(q["ph"].ravel() + 1e-9), q["F"][..., 4].ravel()], 1)
    L = make_pipeline(StandardScaler(), LogisticRegression()).fit(lrf(s), lab)
    scores = lambda q: {"magnitude": q["ph"], "synthetic": q["syn"], "feat-rate": fr[q["top"]], "rate*mag": fr[q["top"]] * q["ph"] ** .25,
                        "learned-nosyn": G.predict(flat(q["F"])).reshape(-1, K), "logistic": L.predict_proba(lrf(q))[:, 1].reshape(-1, K)}
    c, t = scores(S["ca"]), scores(S["te"]); T = S["te"]; good, act = T["good"], T["act"]; out = []
    base = dict(detector=kind, seed=sd, accA=T["ok"].mean(), accB=T["accb"], flip=T["flip"], replic=good.mean(), synreplic=T["noise"]["jitter-0.3"].mean())
    for nm, cal, bad in [(x, "real", ~S["ca"]["good"]) for x in c] + [("magnitude", k, ~v) for k, v in S["ca"]["noise"].items()]:
        sel = t[nm] >= calibrate(c[nm], bad, .1); N = sel.sum(1); loss = (sel & ~good).sum(1) / np.maximum(N, 1)
        out.append(dict(base, score=nm, calib=cal, risk=loss.mean(), size=N.mean(), good=(sel & good).sum(1).mean(), empty=(N == 0).mean(),
                        act_risk=(sel & act & ~good).sum() / max((sel & act).sum(), 1), auc=roc_auc_score(good.ravel(), t[nm].ravel())))
        if nm == "learned-nosyn": keep = sel
    # correctness: replace feature sets, in the explained run and in the rerun
    top = T["top"]; u = keep.any(1); top, kp, XA, XB, cls = top[u], keep[u], A[te][u], B[te][u], T["cls"][u]; N = kp.sum(1)
    Mk = mask_of(top, kp, d); Mr = random_match(XA, top, Mk, rng); Ms = mask_of(top, np.arange(K) < N[:, None], d)
    dr = ~kp & ((~kp).cumsum(1) <= N[:, None]); Md = mask_of(top, dr, d); full = (dr.sum(1) == N)
    sets = {"kept": Mk, "random": Mr, "topshap": Ms, "dropped": Md, "top10": mask_of(top, np.ones_like(kp), d)}; f = []
    for run, X, don in (("A", XA, A[tr]), ("B", XB, B[tr])):
        E = effects(m, X, cls, sets, don, rng); r = dict(detector=kind, seed=sd, run=run, n=len(X), full=full.mean())
        for k, v in E.items(): r[k] = v.mean()
        r.update(dropped_full=E["dropped"][full].mean(), kept_full=E["kept"][full].mean(), win_random=(E["kept"] > E["random"]).mean() + .5 * (E["kept"] == E["random"]).mean())
        f.append(r)
    return out, f

if __name__ == "__main__":
    part, ds, dets, s0, ns, outdir = sys.argv[1:]; A, B, y, feats, grp = {"krono": krono, "cccs": cccs}[ds](part); assert len(y) == EXPECT[ds, part]
    os.makedirs(outdir, exist_ok=True)
    for k in dets.split(","):
        O, F = [], []
        for sd in range(int(s0), int(s0) + int(ns)):
            t0 = time.time(); o, f = one(A, B, y, grp, sd, k); O += o; F += f; print(ds, k, sd, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(O).to_csv(f"{outdir}/{ds}_{k}_select.csv", index=False); pd.DataFrame(F).to_csv(f"{outdir}/{ds}_{k}_correct.csv", index=False)
