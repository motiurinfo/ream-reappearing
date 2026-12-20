"""Pilot for the two guarantees and for the number of paired apps. Pilot apps only. Usage: pilot.py seed0 nseeds outdir"""
from core import *
import pandas as pd, time
A, B, y, f, grp = C.krono("pilot"); s0, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows, bud = [], []
for sd in range(s0, s0 + ns):
    for det in ("lgbm", "mlp"):
        for tr_on in sys.argv[4].split(","):
            t0 = time.time(); rng = np.random.default_rng(sd); tr, sc, ev = split_groups(grp, rng, [.4, .2, .4])
            hp = np.isin(grp[tr], rng.permutation(np.unique(grp[tr]))[::2])      # unpaired: each training app is seen in one environment only
            Xt, yt = {"both": (np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]]), "A": (A[tr], y[tr]), "unpaired": (np.where(hp[:, None], A[tr], B[tr]), y[tr])}[tr_on]; m = R.DET[det](Xt, yt, 2, sd)
            S, V = describe(m, A[sc], B[sc]), describe(m, A[ev], B[ev]); base = dict(seed=sd, det=det, train=tr_on, accA=(V["cls"] == y[ev]).mean(), accB=((m.prob(B[ev])[:, 1] > .5) == y[ev]).mean(), reappear=V["good"].mean())
            for nm, fit in FIT.items():
                O = by_package(curves(out_of_fold(fit, S, grp[sc], sd), S["good"]), grp[sc]); order = order_from(O); Z = by_package(curves(fit(S, sd)(V), V["good"]), grp[ev]); n = len(Z["L"])
                for r in range(100):
                    i = rng.permutation(n); c, t = ({k: v[j] for k, v in Z.items()} for j in (i[: n // 2], i[n // 2:]))
                    for g, j in (("average", limit_average(c)), ("explained", limit_explained(c, order)), ("explained-down", limit_explained(c, down(order)))): rows.append(dict(base, score=nm, goal=g, rep=r, n_cal=n // 2, limit=np.nan if j is None else GRID[j], **measure(t, j)))
            # number of paired apps: one app per package; half trains the predictor, half calibrates. Test: second half of ev packages
            u = rng.permutation(np.unique(grp[ev])); te = np.isin(grp[ev], u[len(u) // 2:]); T = take(V, te); gT = grp[ev][te]
            pool_g = np.r_[grp[sc], grp[ev][~te]]; pool = {k: np.r_[S[k], V[k][~te]] for k in S}
            for m_ in (50, 100, 200, 500, 1000, 2000):
                for r in range(5):
                    q = rng.permutation(len(pool_g)); q = q[np.unique(pool_g[q], return_index=True)[1]]; q = rng.permutation(q)[:m_]
                    if len(q) < m_: continue
                    a, b = take(pool, q[: m_ // 2]), take(pool, q[m_ // 2:])
                    for nm, fit in FIT.items():
                        order = order_from(curves(out_of_fold(fit, a, np.arange(m_ // 2), sd), a["good"])); p = fit(a, sd); c = curves(p(b), b["good"]); Z = by_package(curves(p(T), T["good"]), gT)
                        for g, j in (("average", limit_average(c)), ("explained", limit_explained(c, order)), ("explained-down", limit_explained(c, down(order)))): bud.append(dict(base, score=nm, goal=g, pairs=m_, rep=r, **measure(Z, j)))
            print(sd, det, tr_on, n, f"{time.time() - t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(out + "/guarantee.csv", index=False); pd.DataFrame(bud).to_csv(out + "/pairs.csv", index=False)
