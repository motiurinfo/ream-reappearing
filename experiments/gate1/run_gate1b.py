"""Gate 1b: output-matched perturbation strength, confirmatory seeds. See DECISION_RULE_1B.md.
Usage: python experiments/gate1/run_gate1b.py DATASET [--seeds 47 ...] [--n 150] [--reps 3]"""
import argparse, os, time
import numpy as np
from run_gate1 import (ROOT, KRONO_DIR, MODS, OPS, C, D, train_model, contrib, prob, topk, adjj, perturb)

OUT = os.path.join(ROOT, "results", "gate1b")
SKIP = {"D3_NetSys"}                       # used for app selection only, as in Gate 1
COUNTS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 130, 250, 500, 1000, 2000]
SHARES = [.05, .10, .20]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dataset", choices=list(MODS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[47, 48, 49, 50, 51])
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=OUT); a = ap.parse_args(); ds = a.dataset
    os.makedirs(a.out, exist_ok=True)
    C.DATA_DIR = KRONO_DIR if ds.startswith("krono") else os.path.join(ROOT, "data")
    loaded = {t: D.load_modality(ds, t)[:2] for t in MODS[ds]}
    for seed in a.seeds:
        path = lambda t: os.path.join(a.out, f"{ds}_{t}_s{seed}.npz")
        todo = [t for t in loaded if t not in SKIP and not os.path.exists(path(t))]
        if not todo: continue
        cells = {}; ok = None
        for t, (X, y) in loaded.items():
            Xtr, Xte, ytr, yte = D.make_split(X.astype(float), y, seed)
            m = train_model("lgbm", Xtr, ytr, seed=seed)
            Xtr, Xte, yte = Xtr.to_numpy(), Xte.to_numpy(), yte.to_numpy()
            good = m.predict(Xte) == yte; ok = good if ok is None else ok & good
            cells[t] = (Xtr, Xte, m)
        sel = np.random.default_rng(seed).choice(np.flatnonzero(ok), a.n, replace=False); cls = yte[sel].astype(int)
        for t in todo:
            t0 = time.time(); Xtr, Xte, m = cells[t]; x = Xte[sel]; n, d = x.shape
            pool = {"X": Xtr, "nz": [Xtr[Xtr[:, j] > 0, j] for j in range(d)]}
            tb = topk(contrib(m, x, cls), 10); p0 = prob(m, x, cls); on = (x > 0).sum(1)
            rec = dict(sel=sel, d=d)
            grid = [("n", k) for k in COUNTS if k <= d] + [("f", f) for f in SHARES]
            for oi, op in enumerate(OPS):
                # a count is uninformative once no explained app has that many features to change
                cap = {"remove": on.max(), "swap": max(on.max(), (d - on).max()), "add": (d - on).max(), "marginal": d}[op]
                for gi, (kind, v) in enumerate(grid):
                    if kind == "n" and v > cap: continue
                    Z = np.array([perturb(z, op, v if kind == "n" else max(1, int(round(v * on[i]))), pool, rng)
                                  for r in range(a.reps) for rng in [np.random.default_rng([seed, oi, gi, r])]
                                  for i, z in enumerate(x)])
                    cc = np.tile(cls, a.reps); p = prob(m, Z, cc); q = np.tile(p0, a.reps)
                    J = adjj(np.tile(tb, (a.reps, 1)), topk(contrib(m, Z, cc), 10), 10, d)
                    rec[f"{op}|{kind}{v}"] = np.stack([J, np.abs(p - q), np.abs(logit(p) - logit(q))]).astype(np.float32)
            np.savez_compressed(path(t), **rec)
            print(f"{ds} {t} s{seed} d={d} swap1={rec['swap|n1'][0].mean():.3f} dp={rec['swap|n1'][1].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__": main()
