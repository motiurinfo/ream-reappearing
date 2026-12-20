"""Gate 1: do modality rankings of explanation stability depend on the perturbation?
Usage: python experiments/gate1/run_gate1.py DATASET [--seeds 42 43] [--n 150] [--reps 4]
See DECISION_RULE.md. Writes one .npz per (dataset, modality, seed); finished seeds are skipped."""
import argparse, os, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
from support import config as C
from support import data as D
from support.models import train_model
from support.metrics import detect_feature_type, perturb_instance, expected_random_jaccard

OUT = os.path.join(ROOT, "results", "gate1")
KRONO_DIR = os.environ.get("KRONO_DIR", os.path.join(ROOT, "..", "maldroid_cccs_kronodroid"))
MODS = {"krono_real": ["K1_Syscall", "K2_Perm"], "krono_emu": ["K1_Syscall", "K2_Perm"],
        "maldroid": ["M1", "M2", "M3"], "cccs": ["D1_API", "D2_Memory", "D3_NetSys"]}
BINARISED = {"krono_real": "K1_Syscall", "krono_emu": "K1_Syscall", "maldroid": "M1"}
OPS = ["swap", "remove", "add", "marginal"]
STRENGTHS = [("n", 1), ("n", 2), ("n", 3), ("n", 5), ("f", .05), ("f", .10), ("f", .20)]
KS = (10, 5)


def contrib(model, Z, cls, chunk=400):
    """TreeSHAP values of each row's own class, via LightGBM's multithreaded implementation."""
    nc = len(model.classes_); d = Z.shape[1]; out = np.empty((len(Z), d), np.float32)
    for s in range(0, len(Z), chunk):
        v = np.asarray(model.booster_.predict(Z[s:s+chunk], pred_contrib=True))
        if nc > 2:
            v = v.reshape(len(v), nc, d + 1)[np.arange(len(v)), cls[s:s+chunk]]
        out[s:s+chunk] = v[:, :d]
    return out


def prob(model, Z, cls):
    return model.predict_proba(Z)[np.arange(len(Z)), cls]


def topk(V, k):
    return np.argsort(-np.abs(V), axis=1, kind="stable")[:, :k]


def adjj(A, B, k, d):
    inter = np.array([len(np.intersect1d(a, b)) for a, b in zip(A, B)], float)
    j = inter / (2 * k - inter); e = expected_random_jaccard(k, d)
    return (j - e) / (1 - e)


def perturb(x, op, k, pool, rng):
    """pool = training matrix; the same operation is applied whatever the feature type."""
    z = x.copy(); on = np.flatnonzero(x > 0); off = np.flatnonzero(x == 0)
    if op in ("swap", "remove") and len(on):
        z[rng.choice(on, min(k, len(on)), replace=False)] = 0
    if op in ("swap", "add") and len(off):
        for j in rng.choice(off, min(k, len(off)), replace=False):
            nz = pool["nz"][j]
            if len(nz): z[j] = nz[rng.integers(len(nz))]
    if op == "marginal":
        for j in rng.choice(len(x), min(k, len(x)), replace=False):
            z[j] = pool["X"][rng.integers(len(pool["X"])), j]
    return z


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dataset", choices=list(MODS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", default=OUT); a = ap.parse_args(); ds = a.dataset
    os.makedirs(a.out, exist_ok=True)
    C.DATA_DIR = KRONO_DIR if ds.startswith("krono") else os.path.join(ROOT, "data")
    loaded = {}
    for t in MODS[ds]:
        X, y, _ = D.load_modality(ds, t); loaded[t] = (X.astype(float), y)
    if ds in BINARISED:
        t = BINARISED[ds]; loaded[t + "_bin"] = ((loaded[t][0] > 0).astype(float), loaded[t][1])
    for seed in a.seeds:
        todo = [t for t in loaded if not os.path.exists(os.path.join(a.out, f"{ds}_{t}_s{seed}.npz"))]
        if not todo: continue
        cells = {}; ok = None
        for t, (X, y) in loaded.items():
            Xtr, Xte, ytr, yte = D.make_split(X, y, seed)
            m, m2 = (train_model("lgbm", Xtr, ytr, seed=s) for s in (seed, seed + 100))
            Xtr, Xte, yte = Xtr.to_numpy(), Xte.to_numpy(), yte.to_numpy()
            cells[t] = (Xtr, Xte, m, m2)
            if not t.endswith("_bin"):           # controls do not affect app selection
                good = m.predict(Xte) == yte; ok = good if ok is None else ok & good
        sel = np.random.default_rng(seed).choice(np.flatnonzero(ok), a.n, replace=False)
        cls = yte[sel].astype(int)
        for t in todo:
            t0 = time.time(); Xtr, Xte, m, m2 = cells[t]; x = Xte[sel]; n, d = x.shape
            isb = detect_feature_type(Xtr)
            pool = {"X": Xtr, "nz": [Xtr[Xtr[:, j] > 0, j] for j in range(d)]}
            base = contrib(m, x, cls); p0 = prob(m, x, cls); re = contrib(m2, x, cls)
            tb = {k: topk(base, k) for k in KS if k < d}
            rec = {"sel": sel, "cls": cls, "d": d, "n_common": int(ok.sum()), "binary_share": isb.mean(),
                   "n_active": (x > 0).sum(1)}
            for k in tb: rec[f"reseed|k{k}"] = adjj(tb[k], topk(re, k), k, d)
            conds = [("legacy", None)] + [(o, s) for o in OPS for s in STRENGTHS]
            for ci, (op, s) in enumerate(conds):
                name = op if s is None else f"{op}|{s[0]}{s[1]}"
                Z = []
                for r in range(a.reps):
                    rng = np.random.default_rng([seed, ci, r])
                    for z in x:
                        if op == "legacy": Z.append(perturb_instance(z, isb, rng)); continue
                        k = s[1] if s[0] == "n" else max(1, int(round(s[1] * (z > 0).sum())))
                        Z.append(perturb(z, op, k, pool, rng))
                Z = np.array(Z); cc = np.tile(cls, a.reps); V = contrib(m, Z, cc)
                for k in tb:
                    rec[f"{name}|k{k}"] = adjj(np.tile(tb[k], (a.reps, 1)), topk(V, k), k, d).reshape(a.reps, n).mean(0)
                rec[f"{name}|dp"] = np.abs(prob(m, Z, cc) - np.tile(p0, a.reps)).reshape(a.reps, n).mean(0)
                rec[f"{name}|changed"] = (Z != np.tile(x, (a.reps, 1))).sum(1).reshape(a.reps, n).mean(0)
            np.savez_compressed(os.path.join(a.out, f"{ds}_{t}_s{seed}.npz"), **rec)
            print(f"{ds} {t} s{seed} d={d} common={ok.sum()} legacy={rec['legacy|k10'].mean():.3f} "
                  f"swap5%={rec['swap|f0.05|k10'].mean():.3f} reseed={rec['reseed|k10'].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
