"""DEVELOPMENT ONLY. Stress test: stream cut to the sealed set's size, plus a hindsight-tightened fixed limit. Does refreshing the reappearance predictor with part of the reruns recover coverage at the same rerun budget?"""
import glob, os, pickle, sys
import numpy as np, pandas as pd, lightgbm as lgb
from dev import Threshold, losses, crc, share, GRID, K
fl = lambda F: F.reshape(-1, F.shape[-1]); AL = .1
def fit(F, g, w, sd):
    return lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8),
                     lgb.Dataset(fl(F), g.ravel().astype(int), weight=np.repeat(w, K), categorical_feature=[0]), 200)
def q_of(G, F): return 1 - G.predict(fl(F)).reshape(-1, K)
def stream(d, aud, train_share, W, sd, rng, every=50, weight=3.):
    """Audited apps are split at random: a share trains the predictor, the rest form the rolling calibration window."""
    sc, ca, T = d["sc"], d["ca"], d["te"]; n = len(T["good"]); sel = np.zeros((n, K), bool)
    G = fit(sc["F"], sc["good"], np.ones(len(sc["F"])), sd); a = np.flatnonzero(aud); isT = rng.random(len(a)) < train_share
    old = rng.choice(len(ca["F"]), W, replace=False); cuts = np.r_[0, a[every - 1::every] + 1, n]
    for s, e in zip(cuts[:-1], cuts[1:]):
        seenT, seenC = a[isT & (a < s)], a[~isT & (a < s)]
        if train_share and len(seenT): G = fit(np.r_[sc["F"], T["F"][seenT]], np.r_[sc["good"], T["good"][seenT]], np.r_[np.ones(len(sc["F"])), np.full(len(seenT), weight)], sd)
        q = q_of(G, T["F"][s:e]); blk = losses(Threshold(q, None), T["good"][s:e]); seenC = seenC[-W:]
        buf = []
        if W > len(seenC): o = old[:W - len(seenC)]; buf += list(losses(Threshold(q_of(G, ca["F"][o]), None), ca["good"][o]))
        if len(seenC): buf += list(losses(Threshold(q_of(G, T["F"][seenC]), None), T["good"][seenC]))
        t = crc(np.array(buf), AL); ts = np.empty(e - s); calib = set(a[~isT])
        for i in range(s, e):
            ts[i - s] = t
            if i in calib: buf = buf[1:] + [blk[i - s]]; t = crc(np.array(buf), AL)
        sel[s:e] = q <= ts[:, None]
    return sel
N = 2343; out = []
for f in sorted(glob.glob(os.environ["DEV_CACHE"] + "/*.pkl")):
    d = pickle.load(open(f, "rb")); kind, sd = os.path.basename(f)[:-4].split("_"); sd = int(sd); rng0 = np.random.default_rng(sd + 77)
    keep = np.sort(rng0.choice(len(d["te"]["good"]), N, replace=False)); d["te"] = {k: v[keep] for k, v in d["te"].items()}; T = d["te"]
    G = fit(d["sc"]["F"], d["sc"]["good"], np.ones(len(d["sc"]["F"])), sd); q = q_of(G, T["F"]); L = losses(Threshold(q, None), T["good"])
    t0 = crc(losses(Threshold(q_of(G, d["ca"]["F"]), None), d["ca"]["good"]), AL)
    for b in (.1, .2):
        rng = np.random.default_rng(1000 * sd); aud = rng.random(N) < b; ev = ~aud; res = {"fixed": q <= t0}
        res["roll100"] = stream(d, aud, 0, 100, sd, np.random.default_rng(sd)); res["refresh w5"] = stream(d, aud, .5, 100, sd, np.random.default_rng(sd), weight=5)
        for nm in ("roll100", "refresh w5"):      # constant limit chosen in hindsight to give the same overall error
            r = share(res[nm], T["good"])[ev].mean(); j = np.argmin(np.abs(L[ev].mean(0) - r)); res["hindsight=" + nm] = q <= GRID[j]
        for nm, s in res.items():
            l = share(s, T["good"])[ev]; out.append(dict(det=kind, b=b, method=nm, seed=sd, risk=l.mean(), worst_fifth=max(x.mean() for x in np.array_split(l, 5)), good=(s & T["good"]).sum(1)[ev].mean(), empty=(~s.any(1))[ev].mean(), act_risk=(s & T["act"] & ~T["good"])[ev].sum() / (s & T["act"])[ev].sum()))
o = pd.DataFrame(out); o.to_csv("results/dev_v2/stress.csv", index=False); g = o.groupby(["det", "b", "method"]); r = g.mean(numeric_only=True).drop(columns="seed"); r["max_seed"] = g.risk.max(); print(r.round(3).to_string())
p = o.pivot_table(index=["det", "b", "seed"], columns="method", values="good")
for a, c in (("refresh w5", "roll100"), ("refresh w5", "hindsight=refresh w5"), ("roll100", "hindsight=roll100")): print(a, ">", c, (p[a] > p[c]).groupby(level=[0, 1]).sum().to_dict(), "ratio", (p[a].groupby(level=[0, 1]).mean() / p[c].groupby(level=[0, 1]).mean()).round(2).to_dict())
