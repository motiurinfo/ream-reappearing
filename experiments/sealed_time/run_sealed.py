"""Sealed test of time-adaptive calibration. See DECISION_RULE.md.
Usage: python run_sealed.py {pilot|sealed} detector[,detector] seed_start n_seeds outdir"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../dev_v2", H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
from dev import prepare, share, K
AL = .1

def load(role):
    """Returns features of both runs, labels, dates, packages; training apps first, then the stream in date order."""
    r, e = (pd.read_parquet(C.D + f"kronodroid-2021-{w}-v1.parquet").drop_duplicates("sha256", keep=False) for w in ("real", "emu"))
    c = list(r.columns); a = c.index("Malware") + 1; z = next(i for i, x in enumerate(c) if "ACCESS_" in x); s = [x for x in c[a:z] if x in e.columns]
    for d in (r, e): d["sha256"] = d.sha256.astype(str).str.lower().str.strip()
    r, e = r.set_index("sha256"), e.set_index("sha256"); r = r[r.index.isin(e.index)]
    pk = r.Package.astype(str).str.strip(); h = r.index.str[0]; dt = pd.to_datetime(r.HighestModDate.astype(str), errors="coerce"); yr = dt.dt.year
    pilot = h.isin(list("0123")); conf = h.isin(list("456789ab")) & ~pk.isin(set(pk[pilot])).values
    seal = h.isin(list("cdef")) & ~pk.isin(set(pk[pilot])).values & ~pk.isin(set(pk[conf])).values
    tr, st = (pilot, pilot) if role == "pilot" else (conf, seal)
    tr = np.flatnonzero(tr & yr.between(2008, 2013).values); st = np.flatnonzero(st & yr.between(2014, 2020).values)
    st = st[np.argsort(dt.values[st], kind="stable")]; y = r.Malware.to_numpy(int)
    if role == "sealed":
        assert len(tr) == 18294 and len(st) == 2343 and y[st].sum() == 2020 and pk.iloc[st].nunique() == 2255, (len(tr), len(st), y[st].sum())
        assert not set(pk.iloc[tr]) & set(pk.iloc[st])
    ix = np.r_[tr, st]; r = r.iloc[ix]; e = e.loc[r.index]
    return r[s].to_numpy(float), e[s].to_numpy(float), y[ix], yr.values[ix], pk.values[ix], len(tr)

def roll(s, good, s0, g0, aud, new_only=False):
    """Limit used for app i depends only on reruns before i. The window starts with old calibration apps."""
    S, G = s0.copy(), g0.copy(); t = C.calibrate(S, ~G, AL); out = np.empty(len(s))
    if new_only: S, G = S[:0], G[:0]
    for i in range(len(s)):
        out[i] = t
        if aud[i]:
            S, G = np.r_[S if new_only else S[1:], s[i:i + 1]], np.r_[G if new_only else G[1:], good[i:i + 1]]
            if not new_only or len(S) >= 30: t = C.calibrate(S, ~G, AL)
    return s >= out[:, None]

def one(A, B, y, yr, pk, n0, sd, kind):
    rng = np.random.default_rng(sd); p = rng.permutation(n0); st = np.arange(n0, len(y)); parts = (*np.split(p, [n0 // 2, 3 * n0 // 4]), st)
    m, S = prepare(A, B, y, parts, sd, kind); sc, ca, T = S["sc"], S["ca"], S["te"]; good, act = T["good"], T["act"]; n = len(st)
    u = rng.random(n); aud = u < .2; win = rng.permutation(len(ca["good"]))
    fr = np.array([sc["good"][sc["top"] == j].mean() if (sc["top"] == j).sum() > 5 else .5 for j in range(A.shape[1])])
    X = lambda q: np.stack([fr[q["top"]].ravel(), np.log(q["w"].ravel() + 1e-9), q["F"][..., 4].ravel()], 1)
    L = make_pipeline(StandardScaler(), LogisticRegression()).fit(X(sc), sc["good"].ravel().astype(int))
    sco = {"learned": lambda q: 1 - q["q"], "logistic": lambda q: L.predict_proba(X(q))[:, 1].reshape(-1, K), "feat-rate": lambda q: fr[q["top"]],
           "rate*mag": lambda q: fr[q["top"]] * q["w"] ** .25, "magnitude": lambda q: q["w"]}
    rows, keep = [], {}
    def rec(nm, sel, aud):
        ev = ~aud; l = share(sel, good); sa = (sel & act)[ev]
        r = dict(detector=kind, seed=sd, method=nm, n_eval=ev.sum(), acc=T["ok"].mean(), replic=good.mean(), risk=l[ev].mean(), worst_fifth=max(x.mean() for x in np.array_split(l[ev], 5)),
                 good=(sel & good).sum(1)[ev].mean(), size=sel.sum(1)[ev].mean(), empty=(~sel.any(1))[ev].mean(), act_risk=(sa & ~good[ev]).sum() / max(sa.sum(), 1),
                 risk_malware=l[ev & (y[st] == 1)].mean(), risk_benign=l[ev & (y[st] == 0)].mean(), risk_correct=l[ev & T["ok"]].mean())
        for a in range(2014, 2021): k = ev & (yr[st] == a); r[f"risk_{a}"], r[f"empty_{a}"] = l[k].mean(), (~sel.any(1))[k].mean()
        rows.append(r); return np.where(ev, l, np.nan)
    for nm, f in sco.items():
        s, s0 = f(T), f(ca); w = win[:100]; sel = roll(s, good, s0[w], ca["good"][w], aud); l = rec(nm, sel, aud)
        if nm == "learned":
            keep["adaptive"] = l; fx = s >= C.calibrate(s0, ~ca["good"], AL); keep["fixed"] = rec("fixed", fx, aud); main = sel
            rec("learned 10% reruns", roll(s, good, s0[w], ca["good"][w], u < .1), u < .1)
            for W in (50, 200): rec(f"learned window {W}", roll(s, good, s0[win[:W]], ca["good"][win[:W]], aud), aud)
            rec("learned new reruns only", roll(s, good, s0, ca["good"], aud, True), aud)
    k = main.any(1) & ~aud; top, sl, cls = T["top"][k], main[k], T["cls"][k]; N = sl.sum(1); d = A.shape[1]; i = st[k]
    dr = ~sl & ((~sl).cumsum(1) <= N[:, None]); full = dr.sum(1) == N; Mk = R.mask_of(top, sl, d)
    sets = {"kept": Mk, "random": R.random_match(A[i], top, Mk, rng), "topshap": R.mask_of(top, np.arange(K) < N[:, None], d), "dropped": R.mask_of(top, dr, d)}; cor = []
    for run, Z in (("A", A), ("B", B)):
        E = R.effects(m, Z[i], cls, sets, Z[parts[0]], rng)
        cor.append(dict(detector=kind, seed=sd, run=run, **{a: b.mean() for a, b in E.items()}, kept_full=E["kept"][full].mean(), dropped_full=E["dropped"][full].mean()))
    return rows, cor, keep

if __name__ == "__main__":
    role, dets, s0, ns, outdir = sys.argv[1:]; A, B, y, yr, pk, n0 = load(role); os.makedirs(outdir, exist_ok=True)
    print(role, "train", n0, "stream", len(y) - n0, "features", A.shape[1], pd.Series(yr[n0:]).value_counts().sort_index().to_dict(), flush=True)
    for kind in dets.split(","):
        O, Q, P = [], [], {"adaptive": [], "fixed": []}
        for sd in range(int(s0), int(s0) + int(ns)):
            t0 = time.time(); o, q, l = one(A, B, y, yr, pk, n0, sd, kind); O += o; Q += q; [P[k].append(l[k]) for k in P]; print(kind, sd, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(O).to_csv(f"{outdir}/{kind}_select.csv", index=False); pd.DataFrame(Q).to_csv(f"{outdir}/{kind}_correct.csv", index=False)
        np.savez_compressed(f"{outdir}/{kind}_loss.npz", package=pk[n0:].astype(str), **{k: np.array(v) for k, v in P.items()})
