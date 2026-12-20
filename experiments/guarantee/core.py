"""Error control with fixed limits, on packages. Used by the pilot and by the confirmation run."""
import os, sys
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../followup_rerun", H + "/../confirm_rerun"]
import run_confirm as C, run_followup as R
K, AL, DE = 10, .10, .10
GRID = np.linspace(0, 1, 201)                                     # limits fixed before seeing any data

def split_groups(groups, rng, fracs):
    """Random split by package; fractions of PACKAGES, so packages are exchangeable between parts."""
    u, g = np.unique(groups, return_inverse=True); z = rng.permutation(len(u))[g]; cut = (np.cumsum(fracs) * len(u)).round()
    return [np.flatnonzero(np.searchsorted(cut, z, side="right") == k) for k in range(len(fracs))]

def describe(m, A, B):
    P = m.prob(A); cls = (P[:, 1] > .5).astype(int); pa, pb = m.phi(A, cls), m.phi(B, cls); top = (-np.abs(pa)).argsort(1, kind="stable")[:, :K]
    g = lambda M: np.take_along_axis(M, top, 1); ph = np.abs(g(pa)); n = len(A)
    good = (g(C.ranks(pb)) < K) & (np.sign(g(pb)) == np.sign(g(pa)))
    F = np.stack([top, g(A), ph, ph / np.abs(pa).sum(1, keepdims=True), np.tile(np.arange(K), (n, 1)), np.sign(g(pa)), np.repeat(P[:, [1]], K, 1),
                  np.repeat((A > 0).sum(1)[:, None], K, 1), m.gi[top]], -1)
    return dict(F=F, good=good, act=g(A) > 0, cls=cls, top=top, pa=pa, pb=pb)

def fit_learned(S, sd):
    F = S["F"].reshape(-1, 9); y = S["good"].ravel().astype(int)
    G = lgb.train(dict(objective="binary", verbose=-1, seed=sd, learning_rate=.05, num_leaves=31, num_threads=8), lgb.Dataset(F, y, categorical_feature=[0]), 200)
    return lambda T: G.predict(T["F"].reshape(-1, 9)).reshape(-1, K)

def fit_logistic(S, sd):
    t = S["F"][..., 0].astype(int); d = 200; cnt = np.bincount(t.ravel(), minlength=d); s = np.bincount(t.ravel(), S["good"].ravel(), minlength=d); fr = np.where(cnt > 5, s / np.maximum(cnt, 1), .5)
    X = lambda T: np.stack([fr[T["F"][..., 0].astype(int)].ravel(), np.log(T["F"][..., 2].ravel() + 1e-9), T["F"][..., 4].ravel()], 1)
    L = make_pipeline(StandardScaler(), LogisticRegression()).fit(X(S), S["good"].ravel().astype(int)); return lambda T: L.predict_proba(X(T))[:, 1].reshape(-1, K)
FIT = {"learned": fit_learned, "logistic": fit_logistic}

def take(S, i): return {k: v[i] for k, v in S.items()}

def out_of_fold(fit, S, groups, sd, k=5):
    p = np.zeros(S["good"].shape); f = split_groups(groups, np.random.default_rng(sd), [1 / k] * k)
    for i in f: p[i] = fit(take(S, np.setdiff1d(np.arange(len(p)), i)), sd)(take(S, i))
    return p

def curves(score, good, grid=GRID):
    """Per app and limit: error, monotone error, explained or not, reappearing features."""
    n = (score[:, :, None] >= grid).sum(1); ok = ((score[:, :, None] >= grid) & good[:, :, None]).sum(1); L = (n - ok) / np.maximum(n, 1)
    return dict(L=L, M=np.maximum.accumulate(L[:, ::-1], 1)[:, ::-1], E=(n > 0).astype(float), G=ok.astype(float))

def by_package(Z, groups):
    u, g = np.unique(groups, return_inverse=True); c = np.bincount(g)
    return {k: np.stack([np.bincount(g, v[:, j]) for j in range(v.shape[1])], 1) / c[:, None] for k, v in Z.items()}

def limit_average(Z, al=AL):
    """Conformal risk control: expected average error <= al, silence counted as zero. Index into the grid, or None."""
    b = (Z["M"].sum(0) + 1) / (len(Z["M"]) + 1); ok = np.flatnonzero(b <= al); return ok[0] if len(ok) else None

def pvalues(Z, al=AL, de=DE):
    """Betting p-value (Waudby-Smith and Ramdas) for H: error among explained apps > al, i.e. mean of L + al * (1 - E) > al."""
    W = Z["L"] + al * (1 - Z["E"]); n = len(W); t = np.arange(1, n + 1)[:, None]; mu = (.5 + np.cumsum(W, 0)) / (t + 1); v = (.25 + np.cumsum((W - mu) ** 2, 0)) / (t + 1)
    v = np.r_[np.full((1, W.shape[1]), .25), v[:-1]]; nu = np.minimum(1, np.sqrt(2 * np.log(1 / de) / (n * v)))
    return np.minimum(1, np.exp(-np.maximum(np.cumsum(np.log1p(nu * (al - W)), 0).max(0), 0)))

def limit_explained(Z, order, al=AL, de=DE):
    """Learn-then-test: with probability >= 1-de, error among explained apps <= al. `order` must come from other data."""
    p = pvalues(Z, al, de); best = None
    for j in order:
        if p[j] > de: break
        best = j if best is None else min(best, j)
    return best

def order_from(Z, al=AL, de=DE): return np.argsort(pvalues(Z, al, de), kind="stable")

def measure(Z, j):
    if j is None: return dict(err=0., expl=np.nan, good=0., empty=1.)
    e = Z["E"][:, j].mean(); l = Z["L"][:, j].mean(); return dict(err=l, expl=l / e if e else np.nan, good=Z["G"][:, j].mean(), empty=1 - e)

def down(order):
    """Start at the most promising limit and only move to looser ones."""
    return np.arange(order[0], -1, -1)
