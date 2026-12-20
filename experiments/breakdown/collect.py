"""DESCRIPTIVE, no verdict. One row per (test app, top-10 feature) with its outcome in the real rerun. KronoDroid confirmation apps."""
import os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
A, B, y, f, grp = C.krono("confirm")
r = pd.read_parquet(C.D + "kronodroid-2021-real-v1.parquet", columns=["sha256", "Package", "MalFamily", "HighestModDate"]).drop_duplicates("sha256", keep=False)
e = pd.read_parquet(C.D + "kronodroid-2021-emu-v1.parquet", columns=["sha256"]).drop_duplicates("sha256", keep=False); q = lambda s: s.astype(str).str.lower().str.strip()
r["sha256"] = q(r.sha256); r = r[r.sha256.isin(set(q(e.sha256)))]; pk = r.Package.astype(str).str.strip(); h = r.sha256.str[0]
r = r[h.isin(list("456789ab")) & ~pk.isin(set(pk[h.isin(list("0123"))]))]; assert (r.Package.astype(str).str.strip().values == grp).all()
fam = r.MalFamily.astype(str).str.strip().values; out = []
for kind, ns in (("lgbm", 5), ("mlp", 5), ("rf", 2)):
    for sd in range(500, 500 + ns):
        rng = np.random.default_rng(sd); n = len(y); tr, sc, ca, te = C.split(rng.permutation(n), rng, grp, n); m = R.DET[kind](np.r_[A[tr], B[tr]], np.r_[y[tr], y[tr]], 2, sd)
        P, Q = m.prob(A[te])[:, 1], m.prob(B[te])[:, 1]; cls = (P > .5).astype(int); pa, pb = m.phi(A[te], cls), m.phi(B[te], cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :10]
        g = lambda M: np.take_along_axis(M, top, 1).ravel(); rb = C.ranks(pb); t = lambda v: np.repeat(v, 10)
        out.append(pd.DataFrame(dict(det=kind, seed=sd, app=t(te), feat=top.ravel(), rank=np.tile(np.arange(10), len(te)), va=g(A[te]), vb=g(B[te]), pa=g(pa), pb=g(pb), rb=g(rb), y=t(y[te]), cls=t(cls), flip=t((P > .5) != (Q > .5)), fam=t(fam[te])))); print(kind, sd, flush=True)
d = pd.concat(out); d["good"] = (d.rb < 10) & (np.sign(d.pa) == np.sign(d.pb)); d.to_parquet("results/breakdown/rows.parquet")
pres = pd.DataFrame(dict(feat=range(len(f)), name=f, on_real=(A > 0).mean(0), on_emu=(B > 0).mean(0), med_real=np.median(A, 0), med_emu=np.median(B, 0), rho=[pd.Series(A[:, j]).corr(pd.Series(B[:, j]), method="spearman") for j in range(len(f))],
    mismatch=((A > 0) != (B > 0)).mean(0))); pres.to_csv("results/breakdown/features.csv", index=False)
