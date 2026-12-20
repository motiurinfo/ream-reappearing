"""POST HOC, not in the rule: error among apps that received an explanation. Uses saved per-year and overall rates only."""
import pandas as pd, sys
for R, dets in (("results/sealed_time", ("lgbm", "mlp")), (sys.argv[1], ("lgbm", "mlp"))):
    for k in dets:
        o = pd.read_csv(f"{R}/{k}_select.csv"); r = {}
        for m in ("fixed", "learned", "logistic"):
            d = o[o.method == m]; r[m] = {"all": (d.risk / (1 - d["empty"])).mean(), "max seed": (d.risk / (1 - d["empty"])).max(), "pooled features": (1 - d.good / d["size"]).mean(),
                **{str(y): d[f"risk_{y}"].mean() / (1 - d[f"empty_{y}"].mean()) for y in range(2014, 2021)}}
        print(R[-12:], k); print(pd.DataFrame(r).T.round(3).to_string())
for p, f in (("confirm", "results/confirm_rerun/krono_main.csv"),):
    o = pd.read_csv(f); d = o[(o.alpha == .1) & (o.calib == "real") & (o.score == "learned-nosyn")]; print(p, "same-period error among explained apps", d.risk_nonempty.mean().round(3), "pooled", (1 - d.good / d["size"]).mean().round(3))
