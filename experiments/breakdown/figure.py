"""Figure: which frequently cited features come back in the rerun, and how differently the two environments use them."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42}); INK, MUT, GRID = "#191919", "#666666", "#e4e4e4"
d = pd.read_parquet("results/breakdown/rows.parquet"); F = pd.read_csv("results/breakdown/features.csv").set_index("feat")
D = [("lgbm", "LightGBM", "#257de0", "o"), ("mlp", "Neural network", "#f47230", "s"), ("rf", "Random forest", "#00b894", "^")]
use = d.groupby(["det", "feat"]).size().unstack(0).fillna(0); use = (use / use.sum() * 10).mean(1); top = use.nlargest(20).index
r = d.groupby(["feat", "det"]).good.mean().unstack().loc[top]; n = d.groupby(["feat", "det"]).size().unstack().fillna(0).loc[top]; print(n.min())
o = r.mean(axis=1).sort_values().index; yy = np.arange(len(o))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.06))
a.hlines(yy, r.loc[o].min(axis=1) * 100, r.loc[o].max(axis=1) * 100, color="#c9c9c9", lw=1, zorder=1)
for k, nm, c, m in D: a.scatter(r.loc[o, k] * 100, yy, s=34, c=c, marker=m, edgecolors="white", linewidths=.8, label=nm, zorder=3)
a.set_xlabel("Reappears in the rerun's top 10 (%)", color=MUT); a.set_title("a  How often each feature comes back", loc="left", fontsize=8.5, color=INK, pad=24)
re, em = F.loc[o, "on_real"] * 100, F.loc[o, "on_emu"] * 100; b.hlines(yy, np.minimum(re, em), np.maximum(re, em), color="#c9c9c9", lw=1, zorder=1)
b.scatter(re, yy, s=34, c=INK, edgecolors="white", linewidths=.8, label="Real device", zorder=3); b.scatter(em, yy, s=30, facecolors="white", edgecolors=INK, linewidths=1.2, label="Emulator", zorder=4)
b.set_xlabel("Apps that use the call (%)", color=MUT); b.set_title("b  How often apps use it", loc="left", fontsize=8.5, color=INK, pad=24)
a.set_yticks(yy, [F["name"][i] for i in o], color=INK); a.set_ylim(-.7, len(o) - .3)
for x in (a, b):
    x.set_xlim(-4, 104); x.set_xticks(range(0, 101, 25)); x.grid(axis="x", color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(length=0, colors=MUT); x.spines[:].set_visible(False)
    x.legend(loc="lower left", bbox_to_anchor=(-.02, .995), ncol=3, frameon=False, handletextpad=.2, columnspacing=1, labelcolor=INK, fontsize=7.5)
plt.setp(a.get_yticklabels(), color=INK)
for e in ("pdf", "png"): fig.savefig(f"paper/figs/feature_reappearance.{e}", dpi=200, bbox_inches="tight")
