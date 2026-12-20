"""Apply DECISION_RULE.md to results/gate1/*.npz. Writes effects.csv, means.csv, verdicts.csv."""
import os, sys
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import rankdata, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_gate1 import MODS, BINARISED, OPS, STRENGTHS, OUT
SEEDS = [42, 43, 44, 45, 46]
MATCHED = [f"{o}|{s[0]}{s[1]}" for o in OPS for s in STRENGTHS]
DP_TARGETS = [0.02, 0.05, 0.10]
FAMILY = {"krono_real": "KronoDroid", "krono_emu": "KronoDroid", "maldroid": "CICMalDroid", "cccs": "CCCS"}


def rb(a, b):
    d = np.round(a - b, 12); d = d[d != 0]
    if not len(d): return 0.0
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def summarise(v):
    v = np.array(v, float); m = v.mean(); h = v.std(ddof=1) / np.sqrt(len(v)) * tdist.ppf(.975, len(v) - 1)
    dec = abs(m) >= .20 and (m - h) * (m + h) > 0 and len(set(np.sign(v))) == 1
    return m, m - h, m + h, int(np.sign(m)) if dec else 0


def main():
    eff, means, verd, matched_out = [], [], [], []
    for ds, mods in MODS.items():
        mods = mods + ([BINARISED[ds] + "_bin"] if ds in BINARISED else [])
        R = {(t, s): dict(np.load(os.path.join(OUT, f"{ds}_{t}_s{s}.npz"))) for t in mods for s in SEEDS}
        for t in mods:
            for c in ["legacy"] + MATCHED + ["reseed"]:
                row = dict(dataset=ds, modality=t, d=int(R[t, 42]["d"]), binary_share=float(R[t, 42]["binary_share"]),
                           n_active=np.mean([R[t, s]["n_active"].mean() for s in SEEDS]), condition=c)
                for q in ("k10", "k5", "dp", "changed"):
                    if f"{c}|{q}" in R[t, 42]: row[q] = np.mean([R[t, s][f"{c}|{q}"].mean() for s in SEEDS])
                means.append(row)
        for a, b in combinations(mods, 2):
            for s in SEEDS: assert (R[a, s]["sel"] == R[b, s]["sel"]).all()
            control = a.endswith("_bin") or b.endswith("_bin")
            for k in (10, 5):
                if min(R[a, 42]["d"], R[b, 42]["d"]) < 2 * k: continue
                dec = {}
                for c in ["legacy"] + MATCHED + ["reseed"]:
                    vals = [rb(R[a, s][f"{c}|k{k}"], R[b, s][f"{c}|k{k}"]) for s in SEEDS]
                    m, lo, hi, dd = summarise(vals); dec[c] = dd
                    eff.append(dict(dataset=ds, A=a, B=b, k=k, condition=c, rb=m, lo=lo, hi=hi, decided=dd))
                ms = [dec[c] for c in MATCHED]; L = dec["legacy"]
                rm = 1 in ms and -1 in ms; rl = L != 0 and -L in ms
                verd.append(dict(dataset=ds, A=a, B=b, k=k, control=control, legacy=L, matched_A=ms.count(1),
                    matched_tie=ms.count(0), matched_B=ms.count(-1), reseed=dec["reseed"], reversal_matched=rm, reversal_legacy=rl,
                    verdict="REVERSAL" if rm or rl else "VANISHES" if L and 0 in ms else "ROBUST" if L else "NO LEGACY EFFECT"))
                for o in OPS:                                   # output-matched: interpolate stability at equal |dp|
                    for target in DP_TARGETS:
                        diff = []
                        for s in SEEDS:
                            y = []
                            for t in (a, b):
                                cs = [f"{o}|{x[0]}{x[1]}" for x in STRENGTHS if x[0] == "n"]
                                dp = np.array([R[t, s][f"{c}|dp"].mean() for c in cs]); st = np.array([R[t, s][f"{c}|k{k}"].mean() for c in cs])
                                i = np.argsort(dp); y.append(np.interp(target, dp[i], st[i], left=np.nan, right=np.nan))
                            diff.append(y[0] - y[1])
                        if not np.isnan(diff).any():
                            v = np.array(diff); h = v.std(ddof=1) / np.sqrt(5) * tdist.ppf(.975, 4)
                            matched_out.append(dict(dataset=ds, A=a, B=b, k=k, op=o, dp=target, stab_gap=v.mean(), lo=v.mean() - h, hi=v.mean() + h))
    E, M, V, O = map(pd.DataFrame, (eff, means, verd, matched_out))
    for n, f in (("effects", E), ("means", M), ("verdicts", V), ("output_matched", O)):
        f.round(4).to_csv(os.path.join(OUT, f"{n}.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    print(V.to_string(index=False))
    p = V[(V.k == 10) & ~V.control]; hit = sorted({FAMILY[d] for d in p[p.verdict == "REVERSAL"].dataset})
    print("\nFamilies with a reversal:", hit, "-> GATE 1", "PASS" if len(hit) >= 2 else "NOT PASSED")
    print("Families with a reversal among type-agnostic conditions only:", sorted({FAMILY[d] for d in p[p.reversal_matched].dataset}))
    e = E[(E.k == 10)].pivot_table(index="condition", columns=["dataset", "A", "B"], values="rb", sort=False); print("\n", e.round(2).to_string())
    print("\n", O[O.k == 10].round(3).to_string(index=False))


if __name__ == "__main__": main()
