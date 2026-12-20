"""Development of the rerun-stable detector. See DEV_BAR.md. Pilot apps only."""
import os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../guarantee")
from core import *
import pandas as pd, torch, torch.nn.functional as Fn
torch.set_num_threads(8)

class SNet:
    """Average of `ens` ReLU networks. Attributions are Integrated Gradients of the mean logit, summed over a call's inputs."""
    def __init__(s, A, B, y, grp, sd, match=None, w=0., width=(64, 32), drop=0., pres=False, soft=None, ens=1, ref="empty", epochs=60, lr=1e-3, sigma=1., warm=0, centred=False):
        s.nc, s.pres, s.ref, s.d = 2, pres, ref, A.shape[1]; L = np.log1p(np.r_[A, B]); s.mu, s.sd = L.mean(0), L.std(0) + 1e-9; s.zero = torch.tensor(np.clip(-s.mu / s.sd, -10, 10) + 1e-4, dtype=torch.float32); s.nets = []
        Y = torch.tensor(y, dtype=torch.float32); TA, TB = (Y, Y) if soft is None else (torch.tensor(.5 * q + .5 * y, dtype=torch.float32) for q in soft)
        ZA, ZB = s.z(A), s.z(B)
        for e in range(ens):
            torch.manual_seed(sd * 100 + e); rng = np.random.default_rng(sd * 100 + e); dims = [ZA.shape[1], *width, 1]; net = [torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
            opt = torch.optim.Adam([p for l in net for p in l.parameters()], lr, weight_decay=1e-5); u = np.unique(grp); va = np.isin(grp, rng.choice(u, len(u) // 10, replace=False)); ti, vi = np.flatnonzero(~va), np.flatnonzero(va); best, bad = None, 0
            for ep in range(epochs):
                wt = w * min(1, (ep + 1) / warm) if warm else w
                for b in np.array_split(rng.permutation(ti), max(1, len(ti) // 256)):
                    a_, b_ = ZA[b], ZB[b]; ms = [(torch.rand(len(b), k) >= drop).float() / (1 - drop) for k in width] if drop else None      # same dropout mask for both runs
                    oa, ob = s.f(net, a_, ms), s.f(net, b_, ms); loss = (Fn.binary_cross_entropy_with_logits(oa, TA[b]) + Fn.binary_cross_entropy_with_logits(ob, TB[b])) / 2
                    if match == "embed": h = lambda x: Fn.normalize(s.hid(net, x), dim=1, eps=1e-6); loss = loss + wt * (1 - (h(a_) * h(b_)).sum(1)).mean()
                    elif match:
                        other = b_ if match == "rerun" else s.z(C.jitter(A[b], rng, sigma)); t = (torch.arange(4) + torch.rand(1)) / 4; pa, po = s.ig(net, a_, t), s.ig(net, other, t)
                        if centred:
                            lab = Y[b]; G_ = torch.stack([lab, 1 - lab], 1); G_ = G_ / G_.sum(0).clamp(min=1); cen = (G_.T @ (pa + po) / 2)[(1 - lab).long()]; pa, po = pa - cen, po - cen
                        loss = loss + wt * (1 - (Fn.normalize(pa, dim=1, eps=1e-6) * Fn.normalize(po, dim=1, eps=1e-6)).sum(1)).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad(): v = (Fn.binary_cross_entropy_with_logits(s.f(net, ZA[vi]), Y[vi]) + Fn.binary_cross_entropy_with_logits(s.f(net, ZB[vi]), Y[vi])).item()
                if best is None or v < best[0] - 1e-4 or (match and ep < 15): best, bad = (v, [(l.weight.detach().clone(), l.bias.detach().clone()) for l in net]), 0
                else:
                    bad += 1
                    if bad >= 8: break
            s.nets.append([type("L", (), dict(weight=W, bias=b)) for W, b in best[1]])
        g = np.abs(s.phi(np.r_[A, B][rng.permutation(2 * len(A))[:3000]], None)).mean(0); s.gi = g / g.sum()
    def z(s, X):
        Z = np.clip((np.log1p(X) - s.mu) / s.sd, -10, 10); Z = np.c_[Z, X > 0] if s.pres else Z; return torch.tensor(Z, dtype=torch.float32)
    def base(s): return s.z(np.zeros((1, s.d))) if s.ref == "empty" else torch.cat([torch.zeros(1, s.d), torch.full((1, s.d * s.pres), .5)], 1)
    @staticmethod
    def f(net, x, ms=None, masks=None):
        for i, l in enumerate(net[:-1]):
            x = x @ l.weight.T + l.bias
            if masks is not None: masks.append((x > 0).float())
            x = Fn.relu(x); x = x * ms[i] if ms else x
        return (x @ net[-1].weight.T + net[-1].bias)[:, 0]
    @staticmethod
    def hid(net, x):
        for l in net[:-1]: x = Fn.relu(x @ l.weight.T + l.bias)
        return x
    def ig(s, net, x, t):
        b = s.base(); D = x - b; tot = 0
        for a in t:
            M = []; s.f(net, b + a * D, masks=M); g = net[-1].weight
            for l, m in zip(net[:-1][::-1], M[::-1]): g = (g * m) @ l.weight
            tot = tot + g
        P = D * tot / len(t); P = P[:, :s.d] + P[:, s.d:] if s.pres else P
        return P * (x[:, :s.d] > s.zero) if s.ref == "made" else P
    def prob(s, X):
        Z = s.z(X)
        with torch.no_grad(): p = torch.sigmoid(sum(s.f(n, Z) for n in s.nets) / len(s.nets)).double().numpy()
        return np.stack([1 - p, p], 1)
    def phi(s, X, cls, steps=32):
        Z = s.z(X); t = (torch.arange(steps) + .5) / steps
        with torch.no_grad(): return np.concatenate([(sum(s.ig(n, z, t) for n in s.nets) / len(s.nets)).double().numpy() for z in torch.split(Z, 4096)])

def partner(cls, rng):
    sh = np.arange(len(cls))
    for c in (0, 1): i = rng.permutation(np.flatnonzero(cls == c)); sh[i] = np.roll(i, 1)
    return sh

def report(m, X, sd, full=True):
    """X: dict part -> (A, B, y, grp) for sc, ca, te (and tr for donors)."""
    o = {}; g10 = None
    for part in ("ca", "te"):
        A, B, y, g = X[part]; D = describe(m, A, B); sh = partner(D["cls"], np.random.default_rng(sd)); t = lambda M: np.take_along_axis(M, D["top"], 1); q = D["pb"][sh]; nz = t(D["pa"]) != 0
        D["good"] = D["good"] & nz; D["other"] = (t(C.ranks(q)) < K) & (np.sign(t(q)) == np.sign(t(D["pa"]))) & nz; r, c = D["good"][nz].mean(), D["other"][nz].mean()
        u = dict(accA=(D["cls"] == y).mean(), accB=((m.prob(B)[:, 1] > .5) == y).mean(), reappear=r, chance=c, above=(r - c) / (1 - c), top_active=(D["act"] & nz).sum() / nz.sum(), listed=nz.sum(1).mean()); u["acc"] = (u["accA"] + u["accB"]) / 2; o.update({("val_" if part == "ca" else "") + k: v for k, v in u.items()})
    if not full: return o
    S, V = (describe(m, *X[k][:2]) for k in ("sc", "ca"))
    p = fit_learned(S, sd); j = limit_average(by_package(curves(p(V), V["good"]), X["ca"][3])); sel = (p(D) >= (np.inf if j is None else GRID[j])) & nz; k = (sel & D["good"]).sum(1); z = (sel & D["other"]).sum(1); a = D["act"]
    E = R.effects(m, A, D["cls"], {"top": R.mask_of(D["top"], np.ones_like(sel), A.shape[1]), "all": np.ones_like(A, bool)}, X["tr"][0], np.random.default_rng(sd), draws=5)
    o.update(err=((sel & ~D["good"]).sum(1) / np.maximum(sel.sum(1), 1)).mean(), good=k.mean(), beyond=(k - z).mean(), good_act=(sel & D["good"] & a).sum(1).mean(), beyond_act=((sel & D["good"] & a).sum(1) - (sel & D["other"] & a).sum(1)).mean(), empty=(~sel.any(1)).mean(), influence=E["top"].mean() / E["all"].mean()); return o

def parts(A, B, y, grp, sd):
    rng = np.random.default_rng(sd); return {k: (A[i], B[i], y[i], grp[i]) for k, i in zip(("tr", "sc", "ca", "te"), split_groups(grp, rng, [.4, .2, .2, .2]))}

def soft_labels(X, sd, k=5):
    """Out-of-fold LightGBM probabilities for both runs of the training apps."""
    A, B, y, g = X["tr"]; qa, qb = np.zeros(len(y)), np.zeros(len(y))
    for i in split_groups(g, np.random.default_rng(sd), [1 / k] * k):
        j = np.setdiff1d(np.arange(len(y)), i); m = R.DET["lgbm"](np.r_[A[j], B[j]], np.r_[y[j], y[j]], 2, sd); qa[i], qb[i] = m.prob(A[i])[:, 1], m.prob(B[i])[:, 1]
    return qa, qb

class Made:
    """Any detector, with attributions of calls the app did not make set to zero."""
    def __init__(s, m): s.m, s.gi, s.prob = m, m.gi, m.prob
    def phi(s, X, cls): return s.m.phi(X, cls) * (X > 0)
