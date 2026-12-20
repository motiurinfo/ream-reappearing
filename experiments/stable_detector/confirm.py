"""Final test of the rerun-stable detector. See DECISION_RULE.md. Usage: confirm.py {pilot|used|sealed} seed0 nseeds outdir [check]"""
from dev import *
CF = [("none", 0, 0), ("rerun", .3, 1), ("noise", .3, 1), ("embed", 10., 0)]
src = open(H + "/../guarantee/run.py").read(); src = src[src.index("def load(role)"):src.index("role, s0")]
ns_ = dict(C=C, np=np, pd=pd, H=H + "/../guarantee"); exec(src, ns_); load = ns_["load"]        # exactly the split of the guarantee test

def load_used():
    """Rehearsal at nearly full size: the already used confirmation apps 2008-2013, two thirds of packages for training, one third for evaluation."""
    i, z = src.index("    else:"), src.index("    assert not set(pk[tr])"); t = src[:i] + """    else:
        u = np.random.default_rng(2).permutation(np.unique(pk[conf & old])); k = pk.isin(set(u[: len(u) // 3])).values; tr, ev = conf & old & ~k, conf & old & k
""" + src[z:]; q = dict(ns_); exec(t, q); return q["load"]("used")

def per_app(m, X, sd):
    """One row per test app; same definitions as dev.report."""
    S, V, D = (describe(m, *X[k][:2]) for k in ("sc", "ca", "te")); A, B, y, g = X["te"]
    nz = np.concatenate([np.take_along_axis(d["pa"], d["top"], 1)[None] for d in (D,)])[0] != 0; nv = np.take_along_axis(V["pa"], V["top"], 1) != 0
    V["good"] = V["good"] & nv; D["good"] = D["good"] & nz; sh = partner(D["cls"], np.random.default_rng(sd)); t = lambda M: np.take_along_axis(M, D["top"], 1); q = D["pb"][sh]
    ot = (t(C.ranks(q)) < K) & (np.sign(t(q)) == np.sign(t(D["pa"]))) & nz
    p = fit_learned(S, sd); j = limit_average(by_package(curves(p(V), V["good"]), X["ca"][3])); sel = (p(D) >= (np.inf if j is None else GRID[j])) & nz
    E = R.effects(m, A, D["cls"], {"top": R.mask_of(D["top"], np.ones_like(sel), A.shape[1]), "all": np.ones_like(A, bool)}, X["tr"][0], np.random.default_rng(sd), draws=5)
    n = len(y); e = lambda v: np.broadcast_to(np.asarray(v, float), n) if np.ndim(v) == 0 or len(v) == n else np.full(n, np.mean(v))
    return pd.DataFrame(dict(pkg=g, accA=D["cls"] == y, accB=(m.prob(B)[:, 1] > .5) == y, listed=nz.sum(1), re=D["good"].sum(1), ch=ot.sum(1), n=sel.sum(1), good=(sel & D["good"]).sum(1), by_ch=(sel & ot).sum(1), infl_top=e(E["top"]), infl_all=e(E["all"])))

if __name__ == "__main__":
    role, s0, ns, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; chk = len(sys.argv) > 5; os.makedirs(out, exist_ok=True)
    if role == "sealed" and os.path.exists(out + "/apps.parquet"): sys.exit("output exists: the sealed apps are opened once")
    (A, B, y, grp), (Ae, Be, ye, ge) = load(role) if role != "used" else load_used(); print(role, len(y), "training apps,", len(ye), "evaluation apps,", len(set(ge)), "packages", flush=True); rows = []
    for sd in range(s0, s0 + ns):
        t0 = time.time(); rng = np.random.default_rng(sd); tr, sc = split_groups(grp, rng, [.6, .4]); ca, te = split_groups(ge, rng, [.5, .5])
        X = dict(tr=(A[tr], B[tr], y[tr], grp[tr]), sc=(A[sc], B[sc], y[sc], grp[sc]), ca=(Ae[ca], Be[ca], ye[ca], ge[ca]), te=(Ae[te], Be[te], ye[te], ge[te]))
        a, b, t, g = X["tr"]; q = soft_labels(X, sd)
        for match, w, c in [("LightGBM", 0, 0)] + CF:
            m = Made(R.DET["lgbm"](np.r_[a, b], np.r_[t, t], 2, sd)) if match == "LightGBM" else SNet(a, b, t, g, sd, match=None if match == "none" else match, w=w, centred=bool(c), pres=True, ref="made", width=(256, 128), drop=.3, soft=q, ens=5)
            d = per_app(m, X, sd); rows.append(d.assign(seed=sd, match=match))
            if chk:
                o = report(m, X, sd); r, h = d.re.sum() / d.listed.sum(), d.ch.sum() / d.listed.sum(); z = [((d.accA.mean() + d.accB.mean()) / 2, o["acc"]), ((r - h) / (1 - h), o["above"]), ((d.good - d.by_ch).mean(), o["beyond"]), (((d.n - d.good) / d.n.clip(lower=1)).mean(), o["err"]), (d.infl_top.mean() / d.infl_all.mean(), o["influence"])]
                print(match, "check", max(abs(u - v) for u, v in z), flush=True); assert max(abs(u - v) for u, v in z) < 1e-6
        print(sd, f"{time.time() - t0:.0f}s", flush=True); pd.concat(rows).to_parquet(out + "/apps.parquet", index=False)
