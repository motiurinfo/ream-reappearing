"""DEVELOPMENT ONLY, pilot apps. Influence-aware selection and time-adaptive calibration.
Usage: python dev.py {group|time} detector[,detector] seed_start n_seeds"""
import os, sys, pickle, time
import numpy as np, pandas as pd, lightgbm as lgb
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
K = 10; SUB = ((np.arange(1024)[:, None] >> np.arange(K)) & 1).astype(bool); NS = SUB.sum(1)
GRID = np.r_[-1, np.linspace(0, .6, 241)]

def dates(part="pilot"):
    r = pd.read_parquet(C.D + "kronodroid-2021-real-v1.parquet", columns=["sha256", "HighestModDate"]).drop_duplicates("sha256", keep=False)
    e = pd.read_parquet(C.D + "kronodroid-2021-emu-v1.parquet", columns=["sha256"]).drop_duplicates("sha256", keep=False)
    f = lambda s: s.astype(str).str.lower().str.strip()
    r["sha256"] = f(r.sha256); r = r[r.sha256.isin(set(f(e.sha256)))]; assert part == "pilot"
    return pd.to_datetime(r[r.sha256.str[0].isin(list("0123"))].HighestModDate.astype(str), errors="coerce").values

def prepare(A, B, y, parts, sd, kind):
    """Detector + reappearance predictor; returns predicted failure q, influence w, truth per app."""
    tr, sc, ca, te = parts; m = R.DET[kind](np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]], 2, sd); S = {}
    for k, i in (("sc", sc), ("ca", ca), ("te", te)):
        P = m.prob(A[i]); cls = (P[:, 1] > .5).astype(int); pa = m.phi(A[i], cls); pb = m.phi(B[i], cls)
        top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]; g = lambda M: np.take_along_axis(M, top, 1)
        good = (g(C.ranks(pb)) < K) & (np.sign(g(pb)) == np.sign(g(pa))); ph = np.abs(g(pa))
        F = np.stack([top, g(A[i]), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (len(i), 1)), np.sign(g(pa)),
                      np.repeat(P[:, 1][:, None], K, 1), np.repeat((A[i] > 0).sum(1)[:, None], K, 1), m.gi[top]], -1)
        S[k] = dict(F=F, good=good, top=top, w=ph, act=g(A[i]) > 0, cls=cls, idx=i, ok=cls == y[i])
    fl = lambda F: F.reshape(-1, F.shape[-1])
    G = lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8),
                  lgb.Dataset(fl(S["sc"]["F"]), S["sc"]["good"].ravel().astype(int), categorical_feature=[0]), 200)
    for k in ("ca", "te"): S[k]["q"] = 1 - G.predict(fl(S[k]["F"])).reshape(-1, K)
    return m, S

class Threshold:
    """Current method: keep every feature whose predicted failure is at most t."""
    def __init__(s, q, w): s.q = q
    def pick(s, t): return s.q <= np.reshape(t, (-1, 1))

class Subset:
    """Exact best subset: maximise surviving influence sum (1-q) w^gamma subject to mean predicted failure <= t."""
    def __init__(s, q, w, gamma=1.):
        n = len(q); s.idx = np.empty((n, 1024), np.int16); s.cost = np.empty((n, 1024))
        for a in range(0, n, 1000):
            c = q[a:a + 1000] @ SUB.T / np.maximum(NS, 1); v = ((1 - q[a:a + 1000]) * w[a:a + 1000] ** gamma) @ SUB.T
            o = c.argsort(1, kind="stable"); v = np.take_along_axis(v, o, 1); best = np.maximum.accumulate(v, 1)
            at = np.where(v >= best, np.arange(1024), 0); s.idx[a:a + 1000] = np.take_along_axis(o, np.maximum.accumulate(at, 1), 1); s.cost[a:a + 1000] = np.take_along_axis(c, o, 1)
        s.n = n
    def pick(s, t):
        k = (s.cost <= np.reshape(t, (-1, 1))).sum(1); out = SUB[s.idx[np.arange(s.n), np.maximum(k - 1, 0)]].copy(); out[(k == 0) | (np.ravel(t) < 0)] = False; return out

def share(sel, good): return (sel & ~good).sum(1) / np.maximum(sel.sum(1), 1)

def losses(M, good): return np.stack([share(M.pick(np.full(len(good), t)), good) for t in GRID], 1)      # apps x grid

def crc(L, alpha):
    L = np.maximum.accumulate(L, 1); ok = (L.sum(0) + 1) / (len(L) + 1) <= alpha; return GRID[np.flatnonzero(ok)[-1]] if ok.any() else -1.

METHODS = {"current": Threshold, "subset-count": lambda q, w: Subset(q, w, 0.), "subset-sqrt": lambda q, w: Subset(q, w, .5), "subset-infl": lambda q, w: Subset(q, w, 1.)}

def stats(sel, T):
    g = T["good"]; return dict(risk=share(sel, g).mean(), size=sel.sum(1).mean(), good=(sel & g).sum(1).mean(), empty=(~sel.any(1)).mean(),
                               act_risk=(sel & T["act"] & ~g).sum() / max((sel & T["act"]).sum(), 1), infl=((sel & g) * T["w"]).sum() / T["w"].sum())

def correctness(m, A, B, tr, T, sel, rng):
    u = sel.any(1); i = T["idx"][u]; top, s, cls = T["top"][u], sel[u], T["cls"][u]; n = s.sum(1); d = A.shape[1]; r = {}
    Ms = {"kept": R.mask_of(top, s, d), "top": R.mask_of(top, np.arange(K) < n[:, None], d)}
    for run, X in (("A", A), ("B", B)):
        E = R.effects(m, X[i], cls, Ms, X[tr], rng); r["vs_top_" + run] = E["kept"].mean() / E["top"].mean(); r["eff_" + run] = E["kept"].sum() / len(sel)
    return r

if __name__ == "__main__":
    mode, dets, s0, ns = sys.argv[1:5]; A, B, y, feats, grp = C.krono("pilot"); dt = dates(); assert len(dt) == len(y); out = []
    yr = pd.DatetimeIndex(dt).year.values
    for kind in dets.split(","):
        for sd in range(int(s0), int(s0) + int(ns)):
            rng = np.random.default_rng(sd); ix = rng.permutation(len(y))
            if mode == "group": parts = C.split(ix, rng, grp, len(y))
            else:
                old = ix[(yr[ix] >= 2008) & (yr[ix] <= 2013)]; new = np.flatnonzero((yr >= 2014) & (yr <= 2020)); new = new[np.argsort(dt[new], kind="stable")]
                parts = (*np.split(old, [len(old) // 2, 3 * len(old) // 4]), new)
            m, S = prepare(A, B, y, parts, sd, kind); ca, T = S["ca"], S["te"]
            if mode == "time":
                os.makedirs(os.environ["DEV_CACHE"], exist_ok=True)
                pickle.dump(dict(sc=S["sc"], ca=ca, te=T, yr=yr[T["idx"]], parts=parts, m=m), open(f"{os.environ['DEV_CACHE']}/{kind}_{sd}.pkl", "wb"))
            for nm, M in METHODS.items():
                t = crc(losses(M(ca["q"], ca["w"]), ca["good"]), .1); sel = M(T["q"], T["w"]).pick(np.full(len(T["q"]), t))
                out.append(dict(det=kind, seed=sd, method=nm, t=t, **stats(sel, T), **correctness(m, A, B, parts[0], T, sel, np.random.default_rng(sd))))
            print(kind, sd, flush=True)
    o = pd.DataFrame(out); os.makedirs("results/dev_v2", exist_ok=True); o.to_csv(f"results/dev_v2/{mode}.csv", index=False)
    print(o.groupby(["det", "method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
