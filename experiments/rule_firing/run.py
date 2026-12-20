"""Rule firing across environments. See DECISION_RULE.md.
Usage: python experiments/rule_firing/run.py seed_start n_seeds outdir"""
import hashlib, os, sys, time
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../dev_v2", H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C
from dev import prepare

ALPHA = .1

def holds(X, feats, v):
    """Rows of X on which every condition holds: absent stays absent, a used call stays within a factor of 2."""
    ok = np.ones(len(X), bool)
    for j, a in zip(feats, v):
        x = X[:, j]; ok &= (x == 0) if a == 0 else ((x >= a / 2) & (x <= 2 * a))
    return ok

def one(A, B, y, grp, sd, kind):
    n = len(y); rng = np.random.default_rng(sd); parts = C.split(rng.permutation(n), rng, grp, n); te = parts[3]
    m, S = prepare(A, B, y, parts, sd, kind); ca, t = S["ca"], S["te"]
    sel = (1 - t["q"]) >= C.calibrate(1 - ca["q"], ~ca["good"], ALPHA)
    sup = t["F"][..., 5] > 0                        # attribution supports the malware verdict (cls = 1 below)
    Bben = B[te[y[te] == 0]]; rows = []
    for i in np.flatnonzero((y[te] == 1) & (t["cls"] == 1)):
        top, xa, xb = t["top"][i], A[te[i]], B[te[[i]]]
        full = top[sup[i]]; filt = top[sup[i] & sel[i]]; same = full[:len(filt)]   # top is sorted by |attribution|
        r = dict(seed=sd, app=int(te[i]), len_full=len(full), len_filter=len(filt))
        for k, fs in (("full", full), ("filter", filt), ("same", same)):
            if len(fs) == 0: r["hit_" + k] = r["fa_" + k] = np.nan; continue
            r["hit_" + k] = float(holds(xb, fs, xa[fs])[0]); r["fa_" + k] = holds(Bben, fs, xa[fs]).mean()
        rows.append(r)
    return rows, len(Bben)

def main(s0, ns, outdir):
    os.makedirs(outdir, exist_ok=True)
    print("DECISION_RULE.md sha256", hashlib.sha256(open(H + "/DECISION_RULE.md", "rb").read()).hexdigest(), flush=True)
    A, B, y, f, grp = C.krono("confirm"); assert len(y) == C.EXPECT["krono", "confirm"]
    for kind in ("lgbm", "mlp"):
        rows = []
        for sd in range(int(s0), int(s0) + int(ns)):
            t0 = time.time(); r, nb = one(A, B, y, grp, sd, kind); rows += r
            print(kind, sd, len(r), "detected malware apps,", nb, "benign test apps,", f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(f"{outdir}/{kind}_apps.csv", index=False)

if __name__ == "__main__": main(*sys.argv[1:])
