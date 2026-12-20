"""DEVELOPMENT ONLY, pilot. Simple scores given the same rolling calibration (W=100, 20% reruns, sealed-size stream)."""
import glob, os, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dev import share, K
from run_confirm import calibrate
from refresh import fit, q_of
def roll(s, good, sc, gc, aud, rng, W=100):
    o = rng.choice(len(sc), W, replace=False); S, G = sc[o], gc[o]; t = calibrate(S, ~G, .1); out = np.empty(len(s))
    for i in range(len(s)):
        out[i] = t
        if aud[i]: S, G = np.r_[S[1:], s[i:i+1]], np.r_[G[1:], good[i:i+1]]; t = calibrate(S, ~G, .1)
    return s >= out[:, None]
if __name__ == "__main__":
    R = []
    for f in sorted(glob.glob(os.environ["DEV_CACHE"] + "/*.pkl")):
        d = pickle.load(open(f, "rb")); kind, sd = os.path.basename(f)[:-4].split("_"); sd = int(sd); keep = np.sort(np.random.default_rng(sd + 77).choice(len(d["te"]["good"]), 2343, replace=False))
        T = {k: v[keep] for k, v in d["te"].items()}; sc, ca = d["sc"], d["ca"]
        fr = np.array([sc["good"][sc["top"] == j].mean() if (sc["top"] == j).sum() > 5 else .5 for j in range(90)])
        X = lambda q: np.stack([fr[q["top"]].ravel(), np.log(q["w"].ravel() + 1e-9), q["F"][..., 4].ravel()], 1)
        L = make_pipeline(StandardScaler(), LogisticRegression()).fit(X(sc), sc["good"].ravel()); G = fit(sc["F"], sc["good"], np.ones(len(sc["F"])), sd)
        sco = {"learned": lambda q: 1 - q_of(G, q["F"]), "logistic": lambda q: L.predict_proba(X(q))[:, 1].reshape(-1, K), "feat-rate": lambda q: fr[q["top"]], "rate*mag": lambda q: fr[q["top"]] * q["w"] ** .25, "magnitude": lambda q: q["w"]}
        aud = np.random.default_rng(1000 * sd).random(2343) < .2; ev = ~aud
        for nm, fn in sco.items():
            s = roll(fn(T), T["good"], fn(ca), ca["good"], aud, np.random.default_rng(sd)); l = share(s, T["good"])[ev]
            R.append(dict(det=kind, score=nm, seed=sd, risk=l.mean(), worst_fifth=max(x.mean() for x in np.array_split(l, 5)), good=(s & T["good"]).sum(1)[ev].mean(), empty=(~s.any(1))[ev].mean(), act_risk=(s & T["act"] & ~T["good"])[ev].sum() / max((s & T["act"])[ev].sum(), 1)))
    o = pd.DataFrame(R); o.to_csv("results/dev_v2/simple_adaptive.csv", index=False); print(o.groupby(["det", "score"]).mean().drop(columns="seed").round(3).to_string()); print(o.pivot_table(index=["det", "seed"], columns="score", values="good").round(2).to_string())
