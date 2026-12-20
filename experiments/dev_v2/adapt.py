"""DEVELOPMENT ONLY. Time-adaptive calibration on cached pilot streams (apps 2014-2020 in date order).
A random share b of new apps is rerun ("audited"); no malware label is used. Scored on the non-audited apps only."""
import glob, os, pickle, sys
import numpy as np, pandas as pd
from dev import Threshold, losses, crc, share, GRID, K
AL = .1
def fixed(L, Lc, aud, **k): return np.full(len(L), crc(Lc, AL))
def aci(L, Lc, aud, eta=.02, **k):
    """Online update of the limit: raise it after good audits, lower it after bad ones."""
    t, out = crc(Lc, AL), np.empty(len(L))
    for i in range(len(L)):
        out[i] = t
        if aud[i]: t = np.clip(t + eta * (AL - L[i, np.searchsorted(GRID, t, "right") - 1 if t >= 0 else 0]), -.02, .6)
    return out
def rolling(L, Lc, aud, W=100, rng=None, **k):
    """Recalibrate on the last W reruns; the window starts filled with old calibration apps."""
    buf = list(Lc[rng.choice(len(Lc), W, replace=False)]); t = crc(np.array(buf), AL); out = np.empty(len(L))
    for i in range(len(L)):
        out[i] = t
        if aud[i]: buf = buf[1:] + [L[i]]; t = crc(np.array(buf), AL)
    return out
def growing(L, Lc, aud, **k):
    """Recalibrate on all reruns of new apps so far; old calibration until 30 are available."""
    buf = []; t = crc(Lc, AL); out = np.empty(len(L))
    for i in range(len(L)):
        out[i] = t
        if aud[i]:
            buf.append(L[i])
            if len(buf) >= 30: t = crc(np.array(buf), AL)
    return out
M = {"fixed": (fixed, {}), "aci .01": (aci, dict(eta=.01)), "aci .02": (aci, dict(eta=.02)), "aci .05": (aci, dict(eta=.05)),
     "roll 100": (rolling, dict(W=100)), "roll 200": (rolling, dict(W=200)), "growing": (growing, {})}
out, orc = [], []
for f in sorted(glob.glob(os.environ["DEV_CACHE"] + "/*.pkl")):
    d = pickle.load(open(f, "rb")); kind, sd = os.path.basename(f)[:-4].split("_"); ca, T, yr = d["ca"], d["te"], d["yr"]
    s = Threshold(T["q"], T["w"]); L = losses(s, T["good"]); Lc = losses(Threshold(ca["q"], ca["w"]), ca["good"])
    n = T["good"].sum(1); W = T["w"]; tn = np.take_along_axis(W.cumsum(1), np.maximum(n - 1, 0)[:, None], 1)[:, 0]; orc.append((kind, (W * T["good"]).sum() / tn[n > 0].sum()))
    for b in (.05, .1, .2):
        for rep in range(5):
            rng = np.random.default_rng(1000 * int(sd) + rep); aud = rng.random(len(L)) < b; ev = ~aud
            for nm, (fn, kw) in M.items():
                t = fn(L, Lc, aud, rng=rng, **kw); sel = s.pick(t); l = share(sel, T["good"]); by = pd.Series(l[ev]).groupby(yr[ev]).mean()
                N = np.arange(len(l)); h = N >= len(l) // 2
                out.append(dict(det=kind, b=b, method=nm, seed=sd, risk=l[ev].mean(), late=l[ev & h].mean(), worst_year=by.max(), y2020=by.get(2020), good=(sel & T["good"]).sum(1)[ev].mean(), empty=(~sel.any(1))[ev].mean(),
                                act_risk=(sel & T["act"] & ~T["good"])[ev].sum() / (sel & T["act"])[ev].sum(), audits=aud.sum()))
o = pd.DataFrame(out); o.to_csv("results/dev_v2/adapt.csv", index=False)
g = o.groupby(["det", "b", "method"]); r = g.mean(numeric_only=True); r["max_seed_risk"] = o.groupby(["det", "b", "method", "seed"]).risk.mean().groupby(level=[0, 1, 2]).max()
print(pd.Series(yr).value_counts().sort_index().to_dict()); print(r.round(3).to_string())
print("ceiling: attribution of truly reappearing features / same number of top ones, run A:", pd.DataFrame(orc).groupby(0)[1].mean().round(3).to_dict())
