"""Apply DECISION_RULE_1B.md."""
import os, sys
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from run_gate1 import MODS, OPS
from run_gate1b import OUT, SKIP
FAM = {"krono_real": "KronoDroid", "krono_emu": "KronoDroid", "maldroid": "CICMalDroid", "cccs": "CCCS"}
MARGIN, LO, HI = .05, .03, .10
TARGETS = {1: [.03, .05, .10], 2: [.25, .5, 1.0]}      # 1 = probability (primary), 2 = log-odds (secondary)


def at(R, op, target, q):
    cs = [c for c in R if c.startswith(op + "|n")]
    x = np.array([R[c][q].mean() for c in cs]); y = np.array([R[c][0].mean() for c in cs]); i = np.argsort(x)
    return np.interp(np.log(target), np.log(np.maximum(x[i], 1e-9)), y[i], left=np.nan, right=np.nan)


def main(out=OUT, seeds=(47, 48, 49, 50, 51)):
    h = tdist.ppf(.95, len(seeds) - 1) / np.sqrt(len(seeds)); cells, base = [], []
    for ds, mods in MODS.items():
        mods = [m for m in mods if m not in SKIP]
        R = {(t, s): dict(np.load(os.path.join(out, f"{ds}_{t}_s{s}.npz"))) for t in mods for s in seeds}
        for a, b in combinations(mods, 2):
            for s in seeds: assert (R[a, s]["sel"] == R[b, s]["sel"]).all()
            for op in OPS:
                for q in (1, 2):
                    for tg in TARGETS[q]:
                        g = np.array([at(R[a, s], op, tg, q) - at(R[b, s], op, tg, q) for s in seeds])
                        row = dict(family=FAM[ds], dataset=ds, A=a, B=b, op=op, match="prob" if q == 1 else "logodds", target=tg, testable=not np.isnan(g).any())
                        if row["testable"]:
                            e = g.std(ddof=1) * h; row |= dict(gap=g.mean(), lo90=g.mean() - e, hi90=g.mean() + e, equivalent=abs(g.mean()) + e < MARGIN)
                        cells.append(row)
                for c in [f"{op}|n{k}" for k in (1, 2, 3, 5)] + [f"{op}|f{f}" for f in (.05, .1, .2)]:
                    if c not in R[a, seeds[0]] or c not in R[b, seeds[0]]: continue
                    dp = np.mean([[R[t, s][c][1].mean() for s in seeds] for t in (a, b)])
                    g = np.mean([R[a, s][c][0].mean() - R[b, s][c][0].mean() for s in seeds])
                    base.append(dict(family=FAM[ds], dataset=ds, A=a, B=b, cond=c, how="count" if "|n" in c else "share", dp=dp, gap=g, in_range=LO <= dp <= HI))
    K, B = pd.DataFrame(cells), pd.DataFrame(base)
    K.round(4).to_csv(os.path.join(out, "cells.csv"), index=False); B.round(4).to_csv(os.path.join(out, "unmatched.csv"), index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    for m in ("prob", "logodds"):
        print(f"\n== matched on {m}"); holds = []; testable = 0
        for f in ["KronoDroid", "CICMalDroid", "CCCS"]:
            k = K[(K.family == f) & (K.match == m)]; t = k[k.testable]; b = B[(B.family == f) & B.in_range]
            cg, sg = (b[b.how == w].gap.abs().mean() for w in ("count", "share")); og = t.gap.abs().mean(); eq = t.equivalent.astype(bool).sum()
            hold = len(t) >= 4 and eq / len(t) >= 2/3 and og <= .5 * cg and og <= .5 * sg
            testable += len(t) >= 4; holds += [f] if hold else []
            print(f"{f:12s} testable {len(t)}/{len(k)}  equivalent {eq}  mean|gap| output {og:.3f} count {cg:.3f} (n={sum(b.how=='count')}) share {sg:.3f} (n={sum(b.how=='share')})  holds={hold}")
        if m == "prob":
            v = "REJECTED" if testable < 2 or not holds else "CONFIRMED" if "KronoDroid" in holds and len(holds) >= 2 else "PARTIAL"
            print("GATE 1b:", v, holds)
        t = K[(K.match == m) & K.testable]; print(t.drop(columns=["family", "match", "testable"]).round(3).to_string(index=False))


if __name__ == "__main__": main()
