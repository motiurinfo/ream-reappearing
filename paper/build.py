"""Builds every table and figure in the paper from results/. Run from the project root: python paper/build.py"""
import os, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, T, F = "results/", "paper/tables/", "paper/figs/"; D = ["lgbm", "mlp", "rf"]; N = dict(lgbm="LightGBM", mlp="Neural network", rf="Random forest")
COL = dict(lgbm="#257de0", mlp="#f47230", rf="#00b894"); MK = dict(lgbm="o", mlp="s", rf="^"); INK, MUT, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "axes.titlesize": 8.5})
p1 = lambda v: f"{100 * v:.1f}"; x1 = lambda v: f"{v:.1f}$\\times$"; x2 = lambda v: f"{v:.2f}$\\times$"
def tab(name, spec, head, rows):
    b = "\n".join("\\midrule" if r is None else " & ".join(map(str, r)) + " \\\\" for r in rows)
    open(T + name + ".tex", "w", encoding="utf8", newline="\n").write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\\\\\n\\midrule\n{b}\n\\bottomrule\n\\end{{tabular}}\n")
def clean(a, g="x"):
    a.grid(axis=g, color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0, colors=MUT); a.spines[:].set_visible(False)
def save(f, n):
    for e in ("pdf", "png"): f.savefig(F + n + "." + e, dpi=200, bbox_inches="tight")
    plt.close(f)
fu = {k: pd.read_csv(R + f"followup_rerun/krono_{k}_select.csv") for k in D}; cc = {k: pd.read_csv(R + f"followup_rerun/cccs_{k}_select.csv") for k in D[:2]}
sl = {k: pd.read_csv(R + f"sealed_time/{k}_select.csv") for k in D}; sy = {k: pd.read_csv(R + f"synthetic_control/{k}.csv") for k in D}
km, cm = (pd.read_csv(R + f"confirm_rerun/{x}_main.csv").query("alpha==.1") for x in ("krono", "cccs"))

# --- same-period selection
SC = [("learned-nosyn", "Proposed"), ("logistic", "Logistic regression"), ("rate*mag", "Rate $\\times$ size"), ("feat-rate", "Feature rate"), ("synthetic", "Synthetic stability"), ("magnitude", "Attribution size")]
rows = []
for k in D:
    o = fu[k][fu[k].calib == "real"].assign(expl=lambda q: q.risk / (1 - q["empty"])); m = o.groupby("score")[["risk", "expl", "good", "empty", "act_risk"]].mean()
    if rows: rows.append(None)
    for i, (s, n) in enumerate(SC): v = m.loc[s]; rows.append([N[k] if i == 0 else "", n, p1(v.risk), p1(v.expl), f"{v.good:.2f}", p1(v["empty"]), p1(v.act_risk)])
tab("same_period", "llrrrrr", "Detector & Selection score & Error & \\makecell[r]{Error,\\\\explained apps} & \\makecell[r]{Reappearing\\\\features / app} & \\makecell[r]{Apps with\\\\none (\\%)} & \\makecell[r]{Error, active\\\\features} ", rows)

# --- training source x calibration source
NO = [("jitter-0.3", "Jitter, mild"), ("jitter-1.0", "Jitter, strong"), ("remove-20", "Removal"), ("marginal-20", "Marginal"), ("mixture", "Mixture")]; rows = []
g = {k: sy[k].groupby(["train", "calib"])[["risk", "good"]].mean() for k in D}; c = lambda k, a, b: g[k].loc[(a, b)]
for s, n in NO: rows.append([n] + [p1(c(k, s, s).risk) for k in D] + [p1(c(k, "real", s).risk) for k in D] + [p1(c(k, s, "real").risk) for k in D] + [x1(c(k, "real", "real").good / c(k, s, "real").good) for k in D])
rows += [None, ["Real reruns"] + [p1(c(k, "real", "real").risk) for k in D] * 3 + ["--"] * 3]
tab("sources", "l" + "rrr@{\\hskip 10pt}" * 3 + "rrr", "& \\multicolumn{3}{c}{Train and calibrate} & \\multicolumn{3}{c}{Calibrate only} & \\multicolumn{3}{c}{Train only} & \\multicolumn{3}{c}{\\makecell{Features lost\\\\(train only)}}\\\\\n Noise source & LGB & NN & RF & LGB & NN & RF & LGB & NN & RF & LGB & NN & RF ", rows)

# --- influence
C = {k: pd.read_csv(R + f"followup_rerun/krono_{k}_correct.csv") for k in D}; q = lambda k, r: C[k][C[k].run == r].mean(numeric_only=True); rows = []
for n, a, b in (("$n$ random features outside the top 10", "kept", "random"), ("$n$ largest by attribution", "kept", "topshap"), ("$n$ strongest dropped features", "kept_full", "dropped_full")):
    rows.append([n] + [x2(q(k, r)[a] / q(k, r)[b]) for r in "AB" for k in D])
tab("influence", "l" + "rrr@{\\hskip 12pt}rrr", "& \\multicolumn{3}{c}{Explained run} & \\multicolumn{3}{c}{Rerun}\\\\\n Kept features compared with & LGB & NN & RF & LGB & NN & RF ", rows)
# --- rule firing
P = {k: pd.read_csv(R + f"rule_firing/{k}_per_seed.csv").mean() for k in D[:2]}; rows = []
for n, h, l in (("Full top 10, all detected malware", "full_all", "len_full"), ("Full top 10, apps with a reported rule", "full", None), ("Same length, largest attribution", "same", "len_filter"), ("Reported features only", "filter", "len_filter")):
    rows.append([n] + [z for k in D[:2] for z in ("--" if l is None else f"{P[k][l]:.1f}", p1(P[k]["hit_" + h]), p1(P[k]["fa_" + h]))])
tab("rule_firing", "l" + "rrr@{\\hskip 12pt}rrr", "& \\multicolumn{3}{c}{LightGBM} & \\multicolumn{3}{c}{Neural network}\\\\\n Rule built from & Length & Matches & False alarms & Length & Matches & False alarms ", rows)

# --- newer apps
rows = []
for k in D:
    if rows: rows.append(None)
    o = sl[k].assign(expl=lambda q: q.risk / (1 - q["empty"])); m = o.groupby("method")[["risk", "expl", "worst_fifth", "good", "empty", "act_risk"]].mean(); best = max(("logistic", "feat-rate", "rate*mag", "magnitude"), key=lambda z: m.loc[z].good)
    for i, (s, n) in enumerate((("fixed", "Proposed, fixed"), ("learned", "Proposed, rolling"), (best, dict(SC)[best] + ", rolling"))): v = m.loc[s]; rows.append([N[k] if i == 0 else "", n, p1(v.risk), p1(v.expl), p1(v.worst_fifth), f"{v.good:.2f}", p1(v["empty"]), p1(v.act_risk)])
tab("newer", "llrrrrrr", "Detector & Score and calibration & Error & \\makecell[r]{Error,\\\\explained} & \\makecell[r]{Worst\\\\fifth} & \\makecell[r]{Reappearing\\\\features / app} & \\makecell[r]{Apps with\\\\none (\\%)} & \\makecell[r]{Error,\\\\active} ", rows)

# --- robustness of the instability
env = pd.read_csv(R + "breakdown/environment.csv"); ch = pd.read_csv(R + "breakdown/chance.csv"); cs = pd.read_csv(R + "correlated/select.csv"); cq = pd.read_csv(R + "correlated/chance.csv").rename(columns=dict(detector="det"))
def line(n, e, h): return [n, int(e.d.iloc[0])] + [z for k in D[:2] for z in ((lambda a, b: [p1(a.replic.mean()), p1(a.synreplic.mean()), "--" if b is None else p1(b.chance.mean()), "--" if b is None else f"{b.above.mean():.2f}"])(e[e.detector == k], None if h is None else h[h.det == k]))]
u = env.drop_duplicates(["setting", "detector", "seed"]); w = cs.drop_duplicates(["setting", "detector", "seed"]); rows = [["\\multicolumn{10}{l}{\\textit{Differences between environments} (seeds 500--504)}"]]
for n, a, b in (("All features", "all features", "all"), ("Use differs by at most 20 points", "gap<=20pts", "gap<=20"), ("Use differs by at most 5 points", "gap<=5pts", "gap<=5"), ("Emulator counts aligned", "counts aligned", None), ("Both: 20 points and aligned", "gap<=20 + aligned", None)): rows.append(line(n, u[u.setting == a], ch[ch.setting == b] if b else None))
rows += [None, ["\\multicolumn{10}{l}{\\textit{Correlated features} (seeds 600--609)}"]]
for n, a in (("All features", "all"), ("Pearson $|r|<0.80$", "pearson"), ("Same number removed at random", "random"), ("Spearman $|\\rho|<0.80$", "spearman")): rows.append(line(n, w[w.setting == a], cq[cq.setting == a]))
tab("robust", "lr@{\\hskip 10pt}rrrr@{\\hskip 10pt}rrrr", "& & \\multicolumn{4}{c}{LightGBM} & \\multicolumn{4}{c}{Neural network}\\\\\n Features used & No. & Rerun & Jitter & Chance & Above & Rerun & Jitter & Chance & Above ", rows)

# --- CCCS
rows = []
for k, o in (("lgbm", cm.assign(detector="lgbm")), ("mlp", cc["mlp"])):
    if rows: rows.append(None)
    m = o[o.calib == "real"].groupby("score")[["risk", "good", "empty", "act_risk"]].mean()
    for i, (s, n) in enumerate(SC): v = m.loc[s]; rows.append([N[k] if i == 0 else "", n, p1(v.risk), f"{v.good:.2f}", p1(v["empty"]), p1(v.act_risk)])
tab("cccs", "llrrrr", "Detector & Selection score & Error & \\makecell[r]{Reappearing\\\\features / app} & \\makecell[r]{Apps with\\\\none (\\%)} & \\makecell[r]{Error, active\\\\features} ", rows)

# --- Figure: real rerun vs jitter vs chance
f, a = plt.subplots(figsize=(5.2, 1.9)); chm = ch[ch.setting == "all"].groupby("det").chance.mean()
for i, k in enumerate(D[::-1]):
    u0 = fu[k].drop_duplicates("seed"); r, j = 100 * u0.replic.mean(), 100 * u0.synreplic.mean(); a.hlines(i, r, j, color="#c9c9c9", lw=1.2, zorder=1)
    a.scatter(r, i, s=46, c=INK, zorder=3, label="Real rerun" if i == 0 else None); a.scatter(j, i, s=42, facecolors="white", edgecolors=INK, linewidths=1.3, zorder=3, label="Mild synthetic noise" if i == 0 else None)
    a.text(r, i + .2, f"{r:.0f}", ha="center", color=INK); a.text(j, i + .2, f"{j:.0f}", ha="center", color=INK)
    if k in chm: a.scatter(100 * chm[k], i, s=46, marker="|", c=MUT, linewidths=1.6, zorder=2, label="Chance: another app's rerun" if k == "mlp" else None)
a.set_yticks(range(3), [N[k] for k in D[::-1]]); a.set_ylim(-.5, 2.6); a.set_xlim(0, 100); a.set_xlabel("Top-10 features that reappear (%)", color=MUT); clean(a); plt.setp(a.get_yticklabels(), color=INK)
a.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, frameon=False, handletextpad=.2, columnspacing=1.2, labelcolor=INK); save(f, "real_vs_synthetic")

# --- Figure: calibration on noise
f, a = plt.subplots(figsize=(5.2, 2.5)); nn = NO[:4]
for i, (s, n) in enumerate(nn[::-1]):
    for j, k in enumerate(D):
        v = 100 * fu[k][fu[k].calib == s].risk; y0 = i + .22 * (1 - j); a.hlines(y0, v.min(), v.max(), color=COL[k], lw=1.6, alpha=.45, zorder=2); a.scatter(v.mean(), y0, s=34, c=COL[k], marker=MK[k], edgecolors="white", linewidths=.7, zorder=3, label=N[k] if i == 0 else None)
a.axvline(10, color=INK, lw=1, ls=(0, (4, 3))); a.text(10.8, 3.56, "10% target", color=INK, va="center", fontsize=7.5)
a.set_yticks(range(4), [n for _, n in nn[::-1]]); a.set_ylim(-.5, 3.75); a.set_xlim(0, 70); a.set_xlabel("Reported features that fail to reappear in the real rerun (%)", color=MUT); clean(a); plt.setp(a.get_yticklabels(), color=INK)
a.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, frameon=False, handletextpad=.2, columnspacing=1.2, labelcolor=INK); save(f, "noise_calibration")

# --- Figure: newer apps by year
f, ax = plt.subplots(2, 2, figsize=(6.6, 3.9), sharex=True, gridspec_kw=dict(hspace=.28, wspace=.16)); Y = range(2014, 2021)
for c0, k in enumerate(D[:2]):
    g = sl[k].groupby("method").mean(numeric_only=True); a, b = ax[:, c0]
    for m, n, co, ls, mk in (("fixed", "Fixed", "#8a8a8a", "--", "s"), ("learned", "Rolling", COL[k], "-", "o")):
        a.plot(Y, [100 * g.loc[m, f"risk_{y}"] for y in Y], ls=ls, c=co, marker=mk, ms=4.5, lw=1.8, label=n); b.plot(Y, [100 * g.loc[m, f"empty_{y}"] for y in Y], ls=ls, c=co, marker=mk, ms=4.5, lw=1.8)
    a.plot(Y, [100 * g.loc["learned", f"risk_{y}"] / (1 - g.loc["learned", f"empty_{y}"]) for y in Y], ls=":", c=INK, marker="^", ms=4.5, lw=1.5, label="Rolling, explained apps only")
    a.axhline(10, color=INK, lw=.8, ls=(0, (4, 3))); a.set_ylim(0, 62); b.set_ylim(0, 100); a.set_title(N[k], loc="left", color=INK, pad=18); a.legend(loc="lower left", bbox_to_anchor=(-.03, .97), ncol=3, frameon=False, fontsize=7, handlelength=2, handletextpad=.4, columnspacing=.9, labelcolor=INK)
    for z in (a, b): clean(z, "y"); z.set_xticks(list(Y))
ax[0, 0].set_ylabel("Error (%)", color=MUT); ax[1, 0].set_ylabel("Apps with none (%)", color=MUT); save(f, "newer_apps")
print("built", sorted(os.listdir(T)))

# --- final test (2008-2013): guarantee, number of pairs, rerun-stable detector
g = pd.read_csv(R + "guarantee/confirm/guarantee.csv").assign(over=lambda q: q.expl > .1).groupby(["det", "goal", "score"])[["err", "expl", "over", "good", "empty"]].mean(); rows = []
for k in D[:2]:
    if rows: rows.append(None)
    for i, (go, sc, n) in enumerate((("average", "learned", "Average & Proposed"), ("average", "logistic", " & Logistic regression"), ("explained", "learned", "Explained apps & Proposed"), ("explained", "logistic", " & Logistic regression"))):
        v = g.loc[(k, go, sc)]; rows.append([N[k] if i == 0 else "", n, p1(v.err), p1(v.expl), p1(v.over), f"{v.good:.2f}", p1(v["empty"])])
tab("guarantee", "lllrrrrr", "Detector & Guarantee & Score & Error & \\makecell[r]{Error,\\\\explained} & \\makecell[r]{Splits\\\\above 10\\%} & \\makecell[r]{Reappearing\\\\features / app} & \\makecell[r]{Packages with\\\\none (\\%)} ", rows)
d = pd.read_parquet(R + "stable_detector/confirm/apps.parquet"); d["err"] = (d.n - d.good) / d.n.clip(lower=1); d["none"] = d.n == 0; s = d.groupby(["match", "seed"]); z = s[["accA", "accB", "err", "none"]].mean(); u = s[["re", "ch", "listed", "good", "by_ch", "n", "infl_top", "infl_all"]].sum(); c = s.size()
z["r"], z["c"] = u.re / u.listed, u.ch / u.listed; z["ab"] = (z.r - z.c) / (1 - z.c); z["bey"] = (u.good - u.by_ch) / c; z["infl"] = u.infl_top / u.infl_all; z = z.groupby("match").mean(); z["acc"] = (z.accA + z.accB) / 2; rows = []
for k, n in (("LightGBM", "LightGBM"), (None, None), ("none", "Network, no matching"), ("noise", "+ matching noisy copies"), ("embed", "+ matching hidden layers"), ("rerun", "\\textbf{+ matching explanations}")):
    if k is None: rows.append(None); continue
    v = z.loc[k]; rows.append([n, p1(v.acc), p1(v.r), p1(v.c), f"{v.ab:.2f}", f"{v.bey:.2f}", p1(v.err), p1(v.none), f"{v.infl:.2f}"])
tab("detector", "lrrrrrrrr", "& & \\multicolumn{3}{c}{Top 10} & \\multicolumn{3}{c}{After selection} & \\\\\n Detector & Accuracy & \\makecell[r]{Reappear} & Chance & Above & \\makecell[r]{Features\\\\beyond chance} & Error & \\makecell[r]{Apps with\\\\none (\\%)} & \\makecell[r]{Influence\\\\of top 10} ", rows)
b = pd.read_csv(R + "guarantee/confirm/pairs.csv").query("score=='learned'").groupby(["det", "goal", "pairs"]).good.mean(); f, ax = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True, gridspec_kw=dict(wspace=.08))
for a, k in zip(ax, D[:2]):
    for go, n, ls, mk, co in (("average", "Average error", "-", "o", COL[k]), ("explained", "Error among explained", "--", "s", "#666666")): q = b[(k, go)]; a.plot(q.index, q.values, ls=ls, marker=mk, ms=4.5, lw=1.8, c=co, label=n)
    a.set_xscale("log"); a.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1,000", "2,000"]); a.minorticks_off(); a.set_ylim(0, 1.8); a.set_title(N[k], loc="left", color=INK, pad=18); a.set_xlabel("Apps executed in both environments", color=MUT); clean(a, "y")
    a.legend(loc="lower left", bbox_to_anchor=(-.03, .95), ncol=2, frameon=False, fontsize=7, handlelength=2.4, labelcolor=INK)
ax[0].set_ylabel("Reappearing features / app", color=MUT); save(f, "pairs_needed"); print("built final test")
