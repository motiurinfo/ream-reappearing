"""Stress tests (grouped, temporal, unseen-family splits; active features only; ablations). Exploratory pilot: explanation features certified to survive a real re-execution.
Only uses a hash-defined subset (KronoDroid sha256 starting 0-3, CCCS 0-7); the rest is reserved for confirmation."""
import glob, os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
D = os.environ.get("KRONO_DIR", "../maldroid_cccs_kronodroid") + "/"
K = 10

def krono():
    r = pd.read_parquet(D + "kronodroid-2021-real-v1.parquet").drop_duplicates("sha256", keep=False)
    e = pd.read_parquet(D + "kronodroid-2021-emu-v1.parquet").drop_duplicates("sha256", keep=False)
    c = list(r.columns); a = c.index("Malware") + 1
    z = next(i for i, x in enumerate(c) if "ACCESS_" in x)
    s = [x for x in c[a:z] if x in e.columns]
    r["sha256"] = r.sha256.astype(str); e["sha256"] = e.sha256.astype(str)
    r = r[r.sha256.str[0].str.lower().isin(list("0123"))].set_index("sha256")
    e = e.set_index("sha256"); ix = r.index.intersection(e.index); r, e = r.loc[ix], e.loc[ix]
    return r[s].to_numpy(float), e[s].to_numpy(float), r.Malware.to_numpy(int), s, dict(package=r.Package.astype(str).values, time=pd.to_datetime(r.HighestModDate.astype(str),errors="coerce").dt.year.values)

def cccs():
    def ld(w):
        return pd.concat([pd.read_csv(f).assign(src=os.path.basename(f).split("_" + w)[0])
                          for f in glob.glob(D + f"*_{w}_reboot_Cat.csv")]).drop_duplicates("Hash", keep=False).set_index("Hash")
    b, a = ld("before"), ld("after"); ix = b.index.intersection(a.index); b, a = b.loc[ix], a.loc[ix]
    k = (b.src == a.src).values & ~b.src.isin(["Zero_Day", "No_Category"]).values & b.index.str[0].str.lower().isin(list("01234567"))
    b, a = b[k], a[k]
    f = [x for x in b.columns if x.startswith("API_") and x in a.columns]
    return b[f].to_numpy(float), a[f].to_numpy(float), pd.factorize(b.src)[0], f, dict(family=(b.src+"/"+b.Family.astype(str)).values)

def phi_of(m, X, cls, nc):
    P = m.predict(X, pred_contrib=True).reshape(len(X), -1, X.shape[1] + 1)[:, :, :-1]
    return P[:, 0] if nc == 2 else P[np.arange(len(X)), cls]

def ranks(phi): return (-np.abs(phi)).argsort(1, kind="stable").argsort(1, kind="stable")

def calibrate(score, bad, alpha):
    """Conformal risk control on per-app share of non-replicating features (monotonised)."""
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 201))); n = len(score); lam, worst = np.inf, np.zeros(n)
    for t in grid[::-1]:
        s = score >= t; worst = np.maximum(worst, (s & bad).sum(1) / np.maximum(s.sum(1), 1))
        if (worst.sum() + 1) / (n + 1) > alpha: break
        lam = t
    return lam

def jitter(X, rng):
    return np.round(X * rng.lognormal(0, .3, X.shape))

def run(name, seeds, mode):
    A, B, y, f, meta = {"krono": krono, "cccs": cccs}[name]()
    nc = len(np.unique(y)); print(f"\n== {name} / {mode}: {len(y)} pilot pairs, {len(f)} features, {nc} classes", flush=True); out = []
    for sd in range(seeds):
        rng = np.random.default_rng(sd); ix = rng.permutation(len(y)); n = len(y)
        if mode == "time":
            yr = meta["time"]; old = ix[(yr[ix] >= 2008) & (yr[ix] <= 2013)]; te = ix[(yr[ix] >= 2014) & (yr[ix] <= 2020)]
            q = len(old); tr, sc, ca = np.split(old, [q // 2, 3 * q // 4])
        else:
            u, gg = np.unique(meta[mode], return_inverse=True); pos = rng.permutation(len(u)); z = pos[gg]
            order = np.argsort(z, kind="stable"); c = [int(.4 * n), int(.6 * n), int(.8 * n)]
            c = [np.searchsorted(z[order], z[order][k]) for k in c]; tr, sc, ca, te = np.split(order, c)
        par = dict(objective="binary" if nc == 2 else "multiclass", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8)
        if nc > 2: par["num_class"] = nc
        m = lgb.train(par, lgb.Dataset(np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]]), 200 if nc == 2 else 60)
        gi = m.feature_importance("gain"); gi = gi / gi.sum(); S = {}
        for k, i in (("sc", sc), ("ca", ca), ("te", te)):
            p = m.predict(A[i]); cls = (p > .5).astype(int) if nc == 2 else p.argmax(1)
            pa, pb = phi_of(m, A[i], cls, nc), phi_of(m, B[i], cls, nc)
            qb = m.predict(B[i]); cb = (qb > .5).astype(int) if nc == 2 else qb.argmax(1)
            top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]; g = lambda M: np.take_along_axis(M, top, 1)
            rep = lambda q: (g(ranks(q)) < K) & (np.sign(g(q)) == np.sign(g(pa)))
            syn = np.mean([rep(phi_of(m, jitter(A[i], rng), cls, nc)) for _ in range(10)], 0)
            ph = np.abs(g(pa)); conf = p if nc == 2 else p.max(1)
            F = np.stack([top, g(A[i]), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (len(i), 1)), np.sign(g(pa)),
                          np.repeat(conf[:, None], K, 1), np.repeat((A[i] > 0).sum(1)[:, None], K, 1), gi[top], syn], -1)
            S[k] = dict(F=F, good=rep(pb), synbad=~rep(phi_of(m, jitter(A[i], rng), cls, nc)), top=top, ph=ph, syn=syn + 1e-6 * ph,
                        acc=(cls == y[i]).mean(), accb=(cb == y[i]).mean(), flip=(cls != cb).mean(), act=g(A[i]) > 0)
        s = S["sc"]
        G = lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8),
                      lgb.Dataset(s["F"].reshape(-1, s["F"].shape[-1]), s["good"].ravel().astype(int), categorical_feature=[0]), 200)
        G2 = lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8),
                      lgb.Dataset(s["F"][..., :-1].reshape(-1, s["F"].shape[-1] - 1), s["good"].ravel().astype(int), categorical_feature=[0]), 200)
        fr = np.array([s["good"][s["top"] == j].mean() if (s["top"] == j).sum() > 5 else .5 for j in range(A.shape[1])])
        scores = lambda q: {"magnitude": q["ph"], "synthetic": q["syn"], "feat-rate": fr[q["top"]],
                            "rate*mag": fr[q["top"]] * q["ph"] ** .25, "learned-nosyn": G2.predict(q["F"][..., :-1].reshape(-1, q["F"].shape[-1] - 1)).reshape(-1, K),
                            "learned": G.predict(q["F"].reshape(-1, q["F"].shape[-1])).reshape(-1, K)}
        c, t = scores(S["ca"]), scores(S["te"]); T = S["te"]
        from sklearn.metrics import roc_auc_score
        base = dict(seed=sd, accA=T["acc"], accB=T["accb"], flip=T["flip"], replic=T["good"].mean(), replic_active=T["good"][T["act"]].mean(), synreplic=1 - T["synbad"].mean())
        for a in (.1, .2):
            for nm in c:
                for cal, bad in (("natural", ~S["ca"]["good"]), ("synthetic", S["ca"]["synbad"])):
                    sel = t[nm] >= calibrate(c[nm], bad, a)
                    out.append(dict(base, alpha=a, score=nm, calib=cal, risk=((sel & ~T["good"]).sum(1) / np.maximum(sel.sum(1), 1)).mean(),
                                    size=sel.sum(1).mean(), act_risk=(sel & T["act"] & ~T["good"]).sum() / max((sel & T["act"]).sum(), 1), act_size=(sel & T["act"]).sum(1).mean(), kept_good=(sel & T["good"]).sum() / T["good"].sum(), empty=(sel.sum(1) == 0).mean(),
                                    auc=roc_auc_score(T["good"].ravel(), t[nm].ravel())))
    o = pd.DataFrame(out); print(o.drop_duplicates("seed")[["accA", "accB", "flip", "replic", "replic_active", "synreplic"]].mean().round(3).to_string())
    print(o.groupby(["alpha", "calib", "score"])[["auc", "risk", "size", "act_risk", "act_size", "kept_good", "empty"]].mean().round(3).to_string())
    os.makedirs("results/pilot_rerun", exist_ok=True); o.to_csv(f"results/pilot_rerun/{name}_{mode}.csv", index=False)

for a in sys.argv[2:]: run(*[a.split(":")[0], int(sys.argv[1]), a.split(":")[1]])
