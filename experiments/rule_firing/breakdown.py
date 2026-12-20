"""Descriptive follow-up to the rule-firing analysis (no criteria): how many rule conditions ask that a call
stays absent, and how false alarms differ between rules with and without such conditions.
Usage: python experiments/rule_firing/breakdown.py seed_start n_seeds outfile"""
import os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import run as R

def main(s0, ns, outfile):
    A, B, y, f, grp = R.C.krono("confirm"); out = []
    for kind in ("lgbm", "mlp"):
        rows = []
        for sd in range(int(s0), int(s0) + int(ns)):
            n = len(y); rng = np.random.default_rng(sd); parts = R.C.split(rng.permutation(n), rng, grp, n); te = parts[3]
            m, S = R.prepare(A, B, y, parts, sd, kind); ca, t = S["ca"], S["te"]
            sel = (1 - t["q"]) >= R.C.calibrate(1 - ca["q"], ~ca["good"], R.ALPHA); sup = t["F"][..., 5] > 0; Bben = B[te[y[te] == 0]]
            for i in np.flatnonzero((y[te] == 1) & (t["cls"] == 1)):
                top, xa = t["top"][i], A[te[i]]; full = top[sup[i]]; filt = top[sup[i] & sel[i]]; same = full[:len(filt)]
                for k, fs in (("filter", filt), ("same", same)):
                    if len(fs): rows.append(dict(seed=sd, rule=k, absent=(xa[fs] == 0).mean(), all_absent=bool((xa[fs] == 0).all()),
                                                 fa=R.holds(Bben, fs, xa[fs]).mean()))
        d = pd.DataFrame(rows); g = d.groupby("rule")
        out += [f"== {kind}", "share of conditions that ask a call to stay absent: " + ", ".join(f"{k} {v:.3f}" for k, v in g.absent.mean().items()),
                "rules made only of such conditions: " + ", ".join(f"{k} {v:.3f}" for k, v in g.all_absent.mean().items()),
                "false alarms, rules with only absent conditions: " + ", ".join(f"{k} {v:.3f}" for k, v in d[d.all_absent].groupby("rule").fa.mean().items()),
                "false alarms, rules with at least one used call: " + ", ".join(f"{k} {v:.3f}" for k, v in d[~d.all_absent].groupby("rule").fa.mean().items()), ""]
    open(outfile, "w").write("\n".join(out)); print("\n".join(out))

if __name__ == "__main__": main(*sys.argv[1:])
