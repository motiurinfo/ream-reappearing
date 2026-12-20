"""Recomputes the numbers quoted in the text of main.tex from results/ and prints them beside the quoted value.
Run from the project root: python paper/check_numbers.py"""
import re
import numpy as np, pandas as pd
R = "results/"; bad = 0
def ck(what, quoted, value, tol):
    global bad; ok = abs(quoted - value) <= tol + 1e-9; bad += not ok; print(f"{'ok  ' if ok else 'DIFF'} {what:58s} quoted {quoted:<8g} computed {value:.4g}")
D = ("lgbm", "mlp", "rf"); fu = {k: pd.read_csv(R + f"followup_rerun/krono_{k}_select.csv") for k in D}; sl = {k: pd.read_csv(R + f"sealed_time/{k}_select.csv") for k in D}; sy = {k: pd.read_csv(R + f"synthetic_control/{k}.csv") for k in D}
for k, a, b, fl, aa, ab in (("lgbm", 45, 81, 12, 90.6, 87.3), ("mlp", 36, 84, 15, 89.5, 85.2), ("rf", 50, 83, None, None, None)):
    u = fu[k].drop_duplicates("seed").mean(numeric_only=True) * 100; ck(k + " reappear", a, u.replic, .5); ck(k + " jitter", b, u.synreplic, .5)
    if fl: ck(k + " flips", fl, u.flip, .5); ck(k + " acc A", aa, u.accA, .05); ck(k + " acc B", ab, u.accB, .05)
for k, lo, hi in (("lgbm", 21, 48), ("mlp", 25, 58), ("rf", 17, 38)):
    m = fu[k][fu[k].calib != "real"].groupby("calib").risk.mean() * 100; ck(k + " noise calib min", lo, m.min(), .5); ck(k + " noise calib max", hi, m.max(), .5)
for k, r, e, x, em in (("lgbm", 8.3, 8.7, 2.7, 4.6), ("mlp", 8.5, 10.0, 2.4, 15.4), ("rf", 8.3, 8.3, 2.1, .9)):
    o = fu[k][(fu[k].calib == "real") & (fu[k].score == "learned-nosyn")]; l = fu[k][(fu[k].calib == "real") & (fu[k].score == "logistic")]
    ck(k + " error", r, 100 * o.risk.mean(), .05); ck(k + " explained error", e, 100 * (o.risk / (1 - o["empty"])).mean(), .05); ck(k + " x logistic", x, o.good.mean() / l.good.mean(), .05); ck(k + " empty", em, 100 * o["empty"].mean(), .05)
    best = fu[k][(fu[k].calib == "real") & (fu[k].score != "learned-nosyn")].groupby("score").good.mean().idxmax(); ck(k + " best simple is logistic", 1, best == "logistic", 0)
c = pd.read_csv(R + "confirm_rerun/krono_main.csv").query("alpha==.1 and calib=='real' and score=='learned-nosyn'"); ck("confirm error", 8.2, 100 * c.risk.mean(), .05); ck("confirm max", 8.7, 100 * c.risk.max(), .05); ck("confirm good", 2.1, c.good.mean(), .05); ck("confirm empty", 2.8, 100 * c["empty"].mean(), .05)
for k, lo, hi, a, b in (("lgbm", 30, 50, 2.6, 4.0), ("mlp", 35, 59, 7.6, 18.5)):
    g = sy[k].groupby(["train", "calib"])[["risk", "good"]].mean(); s = [x for x in sy[k].train.unique() if x != "real"]; e = [100 * g.risk[(x, x)] for x in s]; f = [g.good[("real", "real")] / g.good[(x, "real")] for x in s]
    ck(k + " synthetic-only min", lo, min(e), .55); ck(k + " synthetic-only max", hi, max(e), .5); ck(k + " features lost min", a, min(f), .05); ck(k + " features lost max", b, max(f), .06)
z = [100 * g.risk[("real", x)] for k in D[:2] for g in [sy[k].groupby(["train", "calib"])[["risk"]].mean()] for x in ("jitter-0.3", "jitter-1.0", "remove-20", "marginal-20", "mixture")]; ck("real-trained, noise-calibrated min", 1, min(z), .5); ck("same, max", 14, max(z), .5)
for k, fx, ad, ee, ef, em, x, act in (("lgbm", 14.7, 8.8, 13.8, 15.5, 36, 2.0, 12.6), ("mlp", 14.0, 8.3, 13.3, 16.2, 38, 2.6, 11.8)):
    g = sl[k].assign(expl=lambda q: q.risk / (1 - q["empty"])).groupby("method").mean(numeric_only=True); L, F = g.loc["learned"], g.loc["fixed"]
    ck(k + " newer fixed", fx, 100 * F.risk, .05); ck(k + " newer rolling", ad, 100 * L.risk, .05); ck(k + " newer explained", ee, 100 * L.expl, .05); ck(k + " newer fixed explained", ef, 100 * F.expl, .05); ck(k + " newer empty", em, 100 * L["empty"], .5); ck(k + " newer active", act, 100 * L.act_risk, .05)
    ck(k + " newer x best simple", x, L.good / g.loc[["logistic", "feat-rate", "rate*mag", "magnitude"]].good.max(), .05); ck(k + " 2017 error", 29, 100 * L.risk_2017, .5); ck(k + " 2017 explained (about 50)", 50, 100 * L.risk_2017 / (1 - L.empty_2017), 3.5)
    v = [100 * L[f"risk_{y}"] / (1 - L[f"empty_{y}"]) for y in (2014, 2015, 2016)]; ck(k + " 2014-16 explained >= 9", 1, min(v) >= 9, 0); ck(k + " 2014-16 explained <= 14", 1, max(v) <= 14, 0)
    v = [100 * L[f"empty_{y}"] for y in (2018, 2019, 2020)]; ck(k + " 2018-20 empty within 78-92", 1, 77.5 <= min(v) and max(v) <= 92.5, 0); w = sl[k].pivot(index="seed", columns="method", values="risk"); ck(k + " rolling lower in every seed", 1, (w.learned < w.fixed).all(), 0)
h = pd.read_csv(R + "breakdown/chance.csv").query("setting=='all'").groupby("det").mean(numeric_only=True); s = pd.read_csv(R + "breakdown/specific.csv").groupby("det").mean(numeric_only=True)
for k, c0, ab, kp, kc, na, ka, kac, abv in (("lgbm", 28, .23, 92, 57, 53, 93, 39, .81), ("mlp", 21, .21, 90, 41, 42, 91, 39, .83)):
    ck(k + " chance", c0, 100 * h.chance[k], .55); ck(k + " above chance", ab, h.above[k], .005); ck(k + " kept", kp, 100 * s.kept[k], .5); ck(k + " kept chance", kc, 100 * s.kept_chance[k], .5); ck(k + " not made", na, 100 * (1 - s.active_share[k]), .5); ck(k + " kept active", ka, 100 * s.kept_active[k], .5); ck(k + " kept active chance", kac, 100 * s.kept_active_chance[k], .5); ck(k + " kept above chance", abv, (s.kept[k] - s.kept_chance[k]) / (1 - s.kept_chance[k]), .005)
d = pd.read_parquet(R + "breakdown/rows.parquet")
for k, *q in (("lgbm", 63, 11, 15, 11), ("mlp", 47, 12, 25, 17)):
    x = d[(d.det == k) & ~d.good]; v = [((x.va > 0) & (x.vb > 0) & (x.va != x.vb)).mean(), ((x.va > 0) & (x.vb == 0)).mean(), ((x.va == 0) & (x.vb > 0)).mean(), (x.va == x.vb).mean()]
    for n, a, b in zip(("changed", "only A", "only B", "same"), q, v): ck(f"{k} lost: {n}", a, 100 * b, .5)
x = d[(d.det == "lgbm") & (d.y == 1)]; g = x.groupby("fam").good.mean()[x.groupby("fam").app.nunique() >= 100]; ck("families", 11, len(g), 0); ck("family min", 43, 100 * g.min(), .55); ck("family max", 57, 100 * g.max(), .5)
F = pd.read_csv(R + "breakdown/features.csv").set_index("name"); g = d[d.det == "lgbm"].groupby("feat").good.mean(); ck("fsync", 88, 100 * g[F.feat["fsync"]], .5); ck("clock_gettime", 8, 100 * g[F.feat["clock_gettime"]], .55); ck("clock_gettime device", 99, 100 * F.on_real["clock_gettime"], .5); ck("clock_gettime emulator", 44, 100 * F.on_emu["clock_gettime"], .5)
m = pd.read_csv(R + "confirm_rerun/cccs_main.csv").query("alpha==.1"); u = m.drop_duplicates("seed"); ck("cccs reappear", 83, 100 * u.replic.mean(), .5); ck("cccs accuracy", 47, 100 * u.accA.mean(), .5); g = m[m.calib == "real"].pivot(index="seed", columns="score", values="good"); ck("cccs ratio", 1.35, g["learned-nosyn"].mean() / g["synthetic"].mean(), .005); ck("cccs wins", 7, (g["learned-nosyn"] > g["synthetic"]).sum(), 0)
e = m[m.calib != "real"].groupby("calib").risk.mean() * 100; ck("cccs noise min", 3, e.min(), .5); ck("cccs noise max", 13, e.max(), .5)
# --- rule firing (Section "Do rules written from the explanation still match?")
for k, fa_, ff, sm, rp, fs, fr, nr, r1, r2, r3 in (("lgbm", 9, .1, 28, 59, 2.3, 4.8, 14, 10, 10, 2.1), ("mlp", 14, .8, 38, 80, 8.4, 20.8, 18, 10, 10, 2.5)):
    q = pd.read_csv(R + f"rule_firing/{k}_per_seed.csv"); u = q.mean()
    ck(k + " rule: full matches", fa_, 100 * u.hit_full_all, .5); ck(k + " rule: full false alarms", ff, 100 * u.fa_full_all, .05); ck(k + " rule: same-length matches", sm, 100 * u.hit_same, .5)
    ck(k + " rule: reported matches", rp, 100 * u.hit_filter, .5); ck(k + " rule: same-length false alarms", fs, 100 * u.fa_same, .05); ck(k + " rule: reported false alarms", fr, 100 * u.fa_filter, .05)
    ck(k + " rule: no rule", nr, 100 * (1 - u.coverage), .5); ck(k + " rule: R1 seeds", r1, (q.hit_filter > q.hit_same).sum(), 0); ck(k + " rule: R2 seeds", r2, (q.hit_filter > q.hit_full).sum(), 0)
    ck(k + " rule: false-alarm ratio", r3, u.fa_filter / u.fa_same, .05); ck(k + " rule: about twice", 1, 1.9 <= u.hit_filter / u.hit_same <= 2.2, 0)
t = open(R + "rule_firing/breakdown.txt").read(); v = [float(x) for x in re.findall(r"stay absent: filter ([0-9.]+)", t)]
ck("lgbm rule: absent conditions", 3, 100 * v[0], .5); ck("mlp rule: absent conditions", 24, 100 * v[1], .5)
# --- final test
import re
g = pd.read_csv(R + "guarantee/confirm/guarantee.csv"); o = g.assign(over=g.expl > .1).groupby(["det", "goal", "score"])[["err", "expl", "over", "good", "empty"]].mean(); p = pd.read_csv(R + "guarantee/confirm/pairs.csv").groupby(["det", "goal", "score", "pairs"])[["err", "good", "empty"]].mean()
for k, ea, ee, em, e5, sh, xl, s5, s2 in (("lgbm", 8.7, 8.5, 5.6, 8.1, 82, 1.4, 88, 36), ("mlp", 12.2, 7.8, 47, 8.3, 84, 1.6, 73, 35)):
    ck(k + " average: explained error", ea, 100 * o.expl[k, "average", "learned"], .05); ck(k + " strict: explained error", ee, 100 * o.expl[k, "explained", "learned"], .05); ck(k + " strict: none", em, 100 * o["empty"][k, "explained", "learned"], .05); ck(k + " strict: splits above", 3, 100 * o.over[k, "explained", "learned"], .5)
    q = p.loc[k, "average", "learned"]; ck(k + " 500 pairs error", e5, 100 * q.err[500], .05); ck(k + " 500 vs 2000", sh, 100 * q.good[500] / q.good[2000], .5); ck(k + " 500 vs logistic", xl, q.good[500] / p.good[k, "average", "logistic", 500], .05); q = p.loc[k, "explained", "learned"]; ck(k + " strict none, 500", s5, 100 * q["empty"][500], .5); ck(k + " strict none, 2000", s2, 100 * q["empty"][2000], .5)
def det(path):
    d = pd.read_parquet(path); d["none_"] = d.n == 0; d["acc"] = (d.accA.astype(float) + d.accB) / 2; s = d.groupby(["match", "seed"]); z = s[["acc", "none_"]].mean(); u = s[["re", "ch", "listed", "good", "by_ch", "infl_top", "infl_all"]].sum()
    z["r"], z["c"] = u.re / u.listed, u.ch / u.listed; z["ab"] = (z.r - z.c) / (1 - z.c); z["bey"] = (u.good - u.by_ch) / s.size(); z["infl"] = u.infl_top / u.infl_all; return z, z.groupby("match").mean()
Z, m = det(R + "stable_detector/confirm/apps.parquet"); a, b = m.loc["rerun"], m.loc["none"]
for w, q, v, t_ in (("reappear none", 42, 100 * b.r, .5), ("reappear proposed", 57, 100 * a.r, .5), ("chance none", 24, 100 * b.c, .5), ("chance proposed", 29, 100 * a.c, .5), ("above none", .23, b.ab, .005), ("above proposed", .39, a.ab, .005), ("above gain", .16, a.ab - b.ab, .005), ("above noise", .19, m.ab["noise"], .005), ("above embed", .26, m.ab["embed"], .005), ("beyond", 1.78, a.bey, .005), ("beyond vs none", 1.63, a.bey / b.bey, .005), ("beyond vs LGB", 2.45, a.bey / m.bey["LightGBM"], .005),
                    ("beyond vs embed", 1.39, a.bey / m.bey["embed"], .005), ("none proposed", 5, 100 * a.none_, .5), ("none unmatched", 12, 100 * b.none_, .5), ("none LGB", 15, 100 * m.none_["LightGBM"], .5), ("accuracy", 90.4, 100 * a.acc, .05), ("acc vs LGB", 1.3, 100 * (m.acc["LightGBM"] - a.acc), .05), ("acc vs none", .6, 100 * (b.acc - a.acc), .05), ("influence", .68, a.infl, .005), ("influence none", .83, b.infl, .005), ("influence LGB", .82, m.infl["LightGBM"], .005), ("seeds higher", 10, (Z.ab["rerun"] > Z.ab["none"]).sum(), 0)): ck("detector " + w, q, v, t_)
L = open(R + "stable_detector/confirm_result.txt").read()
for w, q, pat, f, t_ in (("gain", (.15, .17), "S2 ", 1, .005), ("acc LGB", (1.6, 1.0), "vs LightGBM -", -1, .05), ("acc none", (.7, .4), "vs none -", -1, .05), ("beyond none", (1.60, 1.66), "S4 ", 1, .005), ("beyond embed", (1.36, 1.41), "features vs embed", 1, .005), ("beyond LGB", (2.38, 2.51), "features vs LightGBM", 1, .005)):
    v = [f * float(x) for x in re.search(r"\[\s*(\S+)\s+([^\]\s]+)\s*\]", L[L.index(pat):]).groups()]; ck("interval low " + w, q[0], v[0], t_); ck("interval high " + w, q[1], v[1], t_)
for n, ab, x, ac in (("used", .14, 1.39, 1.6), ("pilot", .08, 1.20, 3.9)): _, m = det(R + f"stable_detector/rehearsal_{n}/apps.parquet"); ck(n + " rehearsal gain", ab, m.ab["rerun"] - m.ab["none"], .005); ck(n + " rehearsal features", x, m.bey["rerun"] / m.bey["none"], .005); ck(n + " rehearsal accuracy", ac, 100 * (m.acc["LightGBM"] - m.acc["rerun"]), .05)
ck("pilot rehearsal vs embed", .97, m.bey["rerun"] / m.bey["embed"], .005)
f = pd.read_csv(R + "stable_detector/dev/frozen.csv").groupby("match").mean(numeric_only=True); ck("dev above none", .28, f.above["none"], .005); ck("dev above proposed", .40, f.above["rerun"], .005); ck("dev accuracy", 1.8, 100 * (f.acc["LightGBM"] - f.acc["rerun"]), .05)
f = pd.read_csv(R + "stable_detector/dev/stage2.csv"); ck("empty-trace chance", 53, 100 * f[(f.ref == "empty") & (f.match == "none")].val_chance.mean(), .5)
print("\nmismatches:", bad)
