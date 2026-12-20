"""Confirmation of the two guarantees and of the number of paired apps. See DECISION_RULE.md. Usage: run.py {pilot|sealed} seed0 nseeds outdir"""
from core import *
import pandas as pd, time
def load(role):
    r, e = (pd.read_parquet(C.D + f"kronodroid-2021-{w}-v1.parquet").drop_duplicates("sha256", keep=False) for w in ("real", "emu"))
    c = list(r.columns); a = c.index("Malware") + 1; z = next(i for i, x in enumerate(c) if "ACCESS_" in x); s = [x for x in c[a:z] if x in e.columns]
    for d in (r, e): d["sha256"] = d.sha256.astype(str).str.lower().str.strip()
    r, e = r.set_index("sha256"), e.set_index("sha256"); r = r[r.index.isin(e.index)]; pk = r.Package.astype(str).str.strip(); h = r.index.str[0]
    old = pd.to_datetime(r.HighestModDate.astype(str), errors="coerce").dt.year.between(2008, 2013).values
    pilot = h.isin(list("0123")); conf = h.isin(list("456789ab")) & ~pk.isin(set(pk[pilot])).values; seal = h.isin(list("cdef")) & ~pk.isin(set(pk[pilot])).values & ~pk.isin(set(pk[conf])).values
    if role == "pilot":
        u = np.random.default_rng(1).permutation(np.unique(pk[pilot & old])); half = pk.isin(set(u[::2])).values; tr, ev = pilot & old & half, pilot & old & ~half
    else:
        R_ = set(pd.read_csv(H + "/reserved_for_repeat_runs.csv").sha256); tr, ev = conf & old, seal & old & ~r.index.isin(R_); assert tr.sum() == 18294 and ev.sum() == 8253 - len(R_)
    assert not set(pk[tr]) & set(pk[ev]); g = lambda k: (r[s].to_numpy(float)[k], e.loc[r.index, s].to_numpy(float)[k], r.Malware.to_numpy(int)[k], pk.values[k]); return g(tr), g(ev)
role, s0, ns, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; (A, B, y, grp), (Ae, Be, ye, ge) = load(role); os.makedirs(out, exist_ok=True); rows, bud = [], []
print(role, len(y), "training apps,", len(ye), "evaluation apps,", len(set(ge)), "packages", flush=True)
for sd in range(s0, s0 + ns):
    for det in ("lgbm", "mlp"):
        for mode in ("both", "unpaired"):
            t0 = time.time(); rng = np.random.default_rng(sd); tr, sc = split_groups(grp, rng, [.6, .4]); hp = np.isin(grp[tr], rng.permutation(np.unique(grp[tr]))[::2])
            m = R.DET[det](np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]], 2, sd) if mode == "both" else R.DET[det](np.where(hp[:, None], A[tr], B[tr]), y[tr], 2, sd)
            V = describe(m, Ae, Be); base = dict(seed=sd, det=det, accA=(V["cls"] == ye).mean(), accB=((m.prob(Be)[:, 1] > .5) == ye).mean(), reappear=V["good"].mean())
            if mode == "both":
                S = describe(m, A[sc], B[sc])
                for nm, fit in FIT.items():
                    order = order_from(by_package(curves(out_of_fold(fit, S, grp[sc], sd), S["good"]), grp[sc])); Z = by_package(curves(fit(S, sd)(V), V["good"]), ge); n = len(Z["L"])
                    for r in range(200):
                        i = rng.permutation(n); c, t = ({k: v[j] for k, v in Z.items()} for j in (i[: n // 2], i[n // 2:]))
                        for g, j in (("average", limit_average(c)), ("explained", limit_explained(c, order))): rows.append(dict(base, score=nm, goal=g, rep=r, **measure(t, j)))
            else:
                u = rng.permutation(np.unique(ge)); te = np.isin(ge, u[len(u) // 2:]); T = take(V, te); pool = take(V, ~te); gp = ge[~te]
                for m_ in (50, 100, 200, 500, 1000, 2000):
                    for r in range(10):
                        q = rng.permutation(len(gp)); q = rng.permutation(q[np.unique(gp[q], return_index=True)[1]])[:m_]
                        if len(q) < m_: continue
                        a, b = take(pool, q[: m_ // 2]), take(pool, q[m_ // 2:])
                        for nm, fit in FIT.items():
                            p = fit(a, sd); order = order_from(curves(out_of_fold(fit, a, np.arange(m_ // 2), sd), a["good"])); c = curves(p(b), b["good"]); Z = by_package(curves(p(T), T["good"]), ge[te])
                            for g, j in (("average", limit_average(c)), ("explained", limit_explained(c, order))): bud.append(dict(base, score=nm, goal=g, pairs=m_, rep=r, **measure(Z, j)))
            print(sd, det, mode, f"{time.time() - t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(out + "/guarantee.csv", index=False); pd.DataFrame(bud).to_csv(out + "/pairs.csv", index=False)
