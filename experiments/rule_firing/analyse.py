"""Summarises the rule-firing analysis and checks R1-R3 of DECISION_RULE.md.
Usage: python experiments/rule_firing/analyse.py results/rule_firing"""
import sys
import pandas as pd

D = sys.argv[1]; out = []
for kind, name in (("lgbm", "LightGBM"), ("mlp", "Neural network")):
    d = pd.read_csv(f"{D}/{kind}_apps.csv"); c = d[d.len_filter > 0]
    per = pd.DataFrame({
        "coverage": d.groupby("seed").len_filter.apply(lambda s: (s > 0).mean()),
        "len_full": d.groupby("seed").len_full.mean(), "len_filter": c.groupby("seed").len_filter.mean(),
        "hit_full_all": d.groupby("seed").hit_full.mean(), "hit_full": c.groupby("seed").hit_full.mean(),
        "hit_same": c.groupby("seed").hit_same.mean(), "hit_filter": c.groupby("seed").hit_filter.mean(),
        "fa_full_all": d.groupby("seed").fa_full.mean(), "fa_full": c.groupby("seed").fa_full.mean(),
        "fa_same": c.groupby("seed").fa_same.mean(), "fa_filter": c.groupby("seed").fa_filter.mean()})
    r1 = (per.hit_filter > per.hit_same).sum(); r2 = (per.hit_filter > per.hit_full).sum()
    r3 = per.fa_filter.mean() / per.fa_same.mean()
    out += [f"== {name}: {len(d)} detected malware apps over {d.seed.nunique()} seeds",
            "mean over seeds (min-max):"]
    out += [f"  {k:13s} {per[k].mean():.3f} ({per[k].min():.3f}-{per[k].max():.3f})" for k in per]
    out += [f"R1 filter hit > same-length hit in {r1} of 10 seeds: {'MET' if r1 >= 9 else 'NOT MET'}",
            f"R2 filter hit > full hit (same apps) in {r2} of 10 seeds: {'MET' if r2 >= 9 else 'NOT MET'}",
            f"R3 false alarms filter / same-length = {r3:.2f} (limit 1.5): {'MET' if r3 <= 1.5 else 'NOT MET'}", ""]
    per.round(4).to_csv(f"{D}/{kind}_per_seed.csv")
open(f"{D}/analysis.txt", "w").write("\n".join(out)); print("\n".join(out))
