"""Confirmation test for rerun-certified explanations. See DECISION_RULE.md.
Usage: python run_confirm.py {pilot|confirm} dataset variant[,variant] seed_start n_seeds outdir"""
import glob, os, sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
D = os.environ.get("KRONO_DIR", "../maldroid_cccs_kronodroid") + "/"
K = 10
EXPECT = {("krono", "pilot"): 16299, ("krono", "confirm"): 24892, ("cccs", "pilot"): 7888, ("cccs", "confirm"): 8790}

def krono(part):
    r, e = (pd.read_parquet(D + f"kronodroid-2021-{w}-v1.parquet").drop_duplicates("sha256", keep=False) for w in ("real", "emu"))
    c = list(r.columns); a = c.index("Malware") + 1; z = next(i for i, x in enumerate(c) if "ACCESS_" in x)
    s = [x for x in c[a:z] if x in e.columns]
    r["sha256"] = r.sha256.astype(str).str.lower().str.strip(); e["sha256"] = e.sha256.astype(str).str.lower().str.strip()
    r, e = r.set_index("sha256"), e.set_index("sha256")
    r = r[r.index.isin(e.index)]; pk = r.Package.astype(str).str.strip(); h = r.index.str[0]
    pilot = h.isin(list("0123"))
    keep = pilot if part == "pilot" else h.isin(list("456789ab")) & ~pk.isin(set(pk[pilot])).values
    r, pk = r[keep], pk[keep]; e = e.loc[r.index]
    assert (r.Malware.to_numpy(int) == e.Malware.to_numpy(int)).all()
    return r[s].to_numpy(float), e[s].to_numpy(float), r.Malware.to_numpy(int), s, pk.values

def cccs(part):
    def ld(w):
        return pd.concat([pd.read_csv(f).assign(src=os.path.basename(f).split("_" + w)[0])
                          for f in sorted(glob.glob(D + f"*_{w}_reboot_Cat.csv"))]).drop_duplicates("Hash", keep=False).set_index("Hash")
    b, a = ld("before"), ld("after"); ix = b.index.intersection(a.index); b, a = b.loc[ix], a.loc[ix]
    pilot = b.index.str[0].str.lower().isin(list("01234567"))
    k = (b.src == a.src).values & ~b.src.isin(["Zero_Day", "No_Category"]).values & (pilot if part == "pilot" else ~pilot)
    b, a = b[k], a[k]; f = [x for x in b.columns if x.startswith("API_") and x in a.columns]
    return b[f].to_numpy(float), a[f].to_numpy(float), pd.factorize(b.src)[0], f, (b.src + "/" + b.Family.astype(str)).values

def phi_of(m, X, cls, nc):
    P = m.predict(X, pred_contrib=True).reshape(len(X), -1, X.shape[1] + 1)[:, :, :-1]
    return P[:, 0] if nc == 2 else P[np.arange(len(X)), cls]

def ranks(phi): return (-np.abs(phi)).argsort(1, kind="stable").argsort(1, kind="stable")

def calibrate(score, bad, alpha):
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 201))); n = len(score); lam, worst = np.inf, np.zeros(n)
    for t in grid[::-1]:
        s = score >= t; worst = np.maximum(worst, (s & bad).sum(1) / np.maximum(s.sum(1), 1))
        if (worst.sum() + 1) / (n + 1) > alpha: break
        lam = t
    return lam

def jitter(X, rng, sigma): return np.round(X * rng.lognormal(0, sigma, X.shape))

def remove20(X, rng):
    act = X > 0; k = np.maximum(1, np.round(.2 * act.sum(1))).astype(int)
    order = np.where(act, rng.random(X.shape), 2.).argsort(1).argsort(1)      # active features get the lowest ranks
    return np.where(act & (order < k[:, None]), 0, X)

def marginal20(X, rng, donors):
    k = int(round(.2 * X.shape[1])); pick = rng.random(X.shape).argsort(1).argsort(1) < k
    return np.where(pick, donors[rng.integers(len(donors), size=X.shape), np.arange(X.shape[1])], X)

def split(ix, rng, groups, n):
    cuts = [int(.4 * n), int(.6 * n), int(.8 * n)]
    if groups is None: return np.split(ix, cuts)
    u, gg = np.unique(groups, return_inverse=True); z = rng.permutation(len(u))[gg]; order = np.argsort(z, kind="stable")
    parts = np.split(order, [np.searchsorted(z[order], z[order][k]) for k in cuts])
    gs = [set(groups[p]) for p in parts]; assert all(not (gs[i] & gs[j]) for i in range(4) for j in range(i))
    return parts

def one(A, B, y, groups, sd):
    nc = len(np.unique(y)); n = len(y); rng = np.random.default_rng(sd); ix = rng.permutation(n)
    tr, sc, ca, te = split(ix, rng, groups, n)
    par = dict(objective="binary" if nc == 2 else "multiclass", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8)
    if nc > 2: par["num_class"] = nc
    m = lgb.train(par, lgb.Dataset(np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]]), 200 if nc == 2 else 60)
    gi = m.feature_importance("gain"); gi = gi / gi.sum(); S = {}
    for k, i in (("sc", sc), ("ca", ca), ("te", te)):
        p = m.predict(A[i]); cls = (p > .5).astype(int) if nc == 2 else p.argmax(1)
        qb = m.predict(B[i]); cb = (qb > .5).astype(int) if nc == 2 else qb.argmax(1)
        pa = phi_of(m, A[i], cls, nc); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]
        g = lambda M: np.take_along_axis(M, top, 1)
        rep = lambda X: (lambda q: (g(ranks(q)) < K) & (np.sign(g(q)) == np.sign(g(pa))))(phi_of(m, X, cls, nc))
        syn = np.mean([rep(jitter(A[i], rng, .3)) for _ in range(10)], 0)
        noise = {"jitter-0.3": rep(jitter(A[i], rng, .3))}
        if k == "ca":
            noise.update({"jitter-1.0": rep(jitter(A[i], rng, 1.)), "remove-20": rep(remove20(A[i], rng)), "marginal-20": rep(marginal20(A[i], rng, A[tr]))})
        ph = np.abs(g(pa)); conf = p if nc == 2 else p.max(1)
        F = np.stack([top, g(A[i]), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (len(i), 1)), np.sign(g(pa)),
                      np.repeat(conf[:, None], K, 1), np.repeat((A[i] > 0).sum(1)[:, None], K, 1), gi[top], syn], -1)
        S[k] = dict(F=F, good=rep(B[i]), noise=noise, top=top, ph=ph, syn=syn + 1e-6 * ph, act=g(A[i]) > 0, ok=cls == y[i],
                    accb=(cb == y[i]).mean(), flip=(cls != cb).mean())
    s = S["sc"]; flat = lambda F: F.reshape(-1, F.shape[-1]); lab = s["good"].ravel().astype(int)
    gp = dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8)
    G = lgb.train(gp, lgb.Dataset(flat(s["F"]), lab, categorical_feature=[0]), 200)
    G2 = lgb.train(gp, lgb.Dataset(flat(s["F"][..., :-1]), lab, categorical_feature=[0]), 200)
    fr = np.array([s["good"][s["top"] == j].mean() if (s["top"] == j).sum() > 5 else .5 for j in range(A.shape[1])])
    lrf = lambda q: np.stack([fr[q["top"]].ravel(), np.log(q["ph"].ravel() + 1e-9), q["F"][..., 4].ravel()], 1)
    L = make_pipeline(StandardScaler(), LogisticRegression()).fit(lrf(s), lab)
    scores = lambda q: {"magnitude": q["ph"], "synthetic": q["syn"], "feat-rate": fr[q["top"]], "rate*mag": fr[q["top"]] * q["ph"] ** .25,
                        "learned-nosyn": G2.predict(flat(q["F"][..., :-1])).reshape(-1, K), "learned": G.predict(flat(q["F"])).reshape(-1, K),
                        "logistic": L.predict_proba(lrf(q))[:, 1].reshape(-1, K)}
    c, t = scores(S["ca"]), scores(S["te"]); T = S["te"]; good, act = T["good"], T["act"]; out = []
    base = dict(seed=sd, n_test=len(te), accA=T["ok"].mean(), accB=T["accb"], flip=T["flip"], replic=good.mean(), replic_active=good[act].mean(), synreplic=T["noise"]["jitter-0.3"].mean())
    jobs = [(nm, "real", ~S["ca"]["good"]) for nm in c] + [("magnitude", k, ~v) for k, v in S["ca"]["noise"].items()]
    for al in (.1, .2):
        for nm, cal, bad in jobs:
            sel = t[nm] >= calibrate(c[nm], bad, al); N = sel.sum(1); loss = (sel & ~good).sum(1) / np.maximum(N, 1)
            out.append(dict(base, alpha=al, score=nm, calib=cal, risk=loss.mean(), risk_nonempty=loss[N > 0].mean() if (N > 0).any() else np.nan,
                            risk_correct=loss[T["ok"]].mean(), size=N.mean(), good=(sel & good).sum(1).mean(), empty=(N == 0).mean(),
                            act_risk=(sel & act & ~good).sum() / max((sel & act).sum(), 1), act_good=(sel & act & good).sum(1).mean(),
                            auc=roc_auc_score(good.ravel(), t[nm].ravel())))
    return out

def main(part, ds, variants, s0, ns, outdir):
    A, B, y, f, grp = {"krono": krono, "cccs": cccs}[ds](part)
    assert len(y) == EXPECT[ds, part], (len(y), EXPECT[ds, part])
    os.makedirs(outdir, exist_ok=True)
    print(ds, part, len(y), "apps", len(f), "features", len(set(grp)), "groups", flush=True)
    for v in variants.split(","):
        a, b, yy, g = A, B, y, grp
        if v == "random": g = None
        elif v == "swapped": a, b = B, A
        elif v == "no-total": j = [i for i, x in enumerate(f) if x != "nr_syscalls"]; assert len(j) == len(f) - 1; a, b = A[:, j], B[:, j]
        elif v == "no-smsreg": k = grp != "Riskware/smsreg"; assert k.sum() < len(k); a, b, yy, g = A[k], B[k], y[k], grp[k]
        else: assert v == "main", v
        rows = []
        for sd in range(int(s0), int(s0) + int(ns)):
            t0 = time.time(); rows += one(a, b, yy, g, sd); print(ds, v, sd, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).assign(dataset=ds, variant=v).to_csv(f"{outdir}/{ds}_{v}.csv", index=False)

if __name__ == "__main__": main(*sys.argv[1:])
