"""Rerun-stable detector, pilot apps only. See PILOT_BAR.md. Usage: pilot.py seed0 nseeds outdir"""
import os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../guarantee")
from core import *
import pandas as pd, torch, torch.nn.functional as Fn
from types import SimpleNamespace
torch.set_num_threads(8)
class TNet(R.Net):
    """Same network and explainer as run_followup.Net, trained in PyTorch with an extra rerun term."""
    def __init__(s, A, B, y, sd, kind="plain", w=0., epochs=40, tau=.1, wd=1e-5):
        if kind == "l2": wd, kind = w, "plain"
        ctl = kind; kind = "cosine" if kind.startswith("cos-") else kind
        s.nc = 2; L = np.log1p(np.r_[A, B]); s.mu, s.sd = L.mean(0), L.std(0) + 1e-9; torch.manual_seed(sd); rng = np.random.default_rng(sd); d = A.shape[1]
        ZA, ZB = (torch.tensor(s.z(X), dtype=torch.float32) for X in (A, B)); Y = torch.tensor(y, dtype=torch.float32)
        net = [torch.nn.Linear(a, b) for a, b in ((d, 64), (64, 32), (32, 1))]; opt = torch.optim.Adam([p for l in net for p in l.parameters()], 1e-3, weight_decay=wd)
        def f(x, masks=False):
            h1 = net[0](x); h2 = net[1](Fn.relu(h1)); o = net[2](Fn.relu(h2))[:, 0]; return (o, h1 > 0, h2 > 0) if masks else o
        def phi(z):                                                # 4-step Integrated Gradients, differentiable in the weights
            g = 0
            for a in (torch.arange(4) + torch.rand(1)) / 4:
                _, m1, m2 = f(z * a, True); g = g + ((net[2].weight * m2) @ net[1].weight * m1) @ net[0].weight
            return z * g / 4
        def partner_input(b):                                       # controls: what the explanation of run A is compared with
            if ctl == "cos-other":                                  # rerun of ANOTHER app with the same label
                q = np.arange(len(b)); lab = y[b]
                for c in (0, 1): i = np.flatnonzero(lab == c); q[i] = np.roll(i, 1)
                return ZB[b[q]]
            if ctl.startswith("cos-jit"): return torch.tensor(s.z(C.jitter(A[b], rng, float(ctl[7:]))), dtype=torch.float32)
            return ZB[b]
        val = rng.random(len(y)) < .1; ti = np.flatnonzero(~val); vi = np.flatnonzero(val); best, bad = None, 0
        for ep in range(epochs):
            tot = 0
            for b in np.array_split(rng.permutation(ti), max(1, len(ti) // 256)):
                a_, b_, t = ZA[b], ZB[b], Y[b]
                if kind == "swap": k = torch.rand_like(a_) < .5; a_, b_ = torch.where(k, a_, b_), torch.where(k, b_, a_)
                oa, ob = f(a_), f(b_); loss = (Fn.binary_cross_entropy_with_logits(oa, t) + Fn.binary_cross_entropy_with_logits(ob, t)) / 2
                if kind == "logit": loss = loss + w * ((torch.sigmoid(oa) - torch.sigmoid(ob)) ** 2).mean()
                if kind == "embed":                                     # consistency of hidden representations, as in Kaya et al.
                    h = lambda x: Fn.normalize(Fn.relu(net[1](Fn.relu(net[0](x)))), dim=1, eps=1e-6); loss = loss + w * (1 - (h(a_) * h(b_)).sum(1)).mean()
                if kind in ("cosine", "contrast"):
                    pa, pb = Fn.normalize(phi(a_), dim=1, eps=1e-6), Fn.normalize(phi(partner_input(b)), dim=1, eps=1e-6)
                    if kind == "cosine": loss = loss + w * (1 - (pa * pb).sum(1)).mean()
                    else:
                        M = (pa @ pb.T) / tau; M = M.masked_fill(t[:, None] != t[None], -1e9); i = torch.arange(len(b)); loss = loss + w * (Fn.cross_entropy(M, i) + Fn.cross_entropy(M.T, i)) / 2
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
            with torch.no_grad(): v = (Fn.binary_cross_entropy_with_logits(f(ZA[vi]), Y[vi]) + Fn.binary_cross_entropy_with_logits(f(ZB[vi]), Y[vi])).item()
            if best is None or v < best[0] - 1e-4 or kind in ("cosine", "contrast", "embed") and ep < 15: best, bad = (v, [(l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy()) for l in net]), 0
            else:
                bad += 1
                if bad >= 8: break
        s.m = SimpleNamespace(coefs_=[w_ for w_, _ in best[1]], intercepts_=[b_ for _, b_ in best[1]]); g = np.abs(s.phi(np.r_[A, B][:4000], np.ones(min(4000, 2 * len(A)), int))).mean(0); s.gi = g / g.sum()
    def prob(s, X): p = 1 / (1 + np.exp(-np.clip(s.out(s.z(X), None), -30, 30))); return np.stack([1 - p, p], 1)

def partner(cls, rng):
    sh = np.arange(len(cls))
    for c in (0, 1): i = np.flatnonzero(cls == c); sh[i] = np.roll(rng.permutation(i), 1) if len(i) < 2 else (lambda q: q[np.argsort(np.roll(q, 1))])(rng.permutation(i))
    return sh
def agree(m, A, B, y, sd):
    D = describe(m, A, B); sh = partner(D["cls"], np.random.default_rng(sd)); g = lambda M: np.take_along_axis(M, D["top"], 1); q = D["pb"][sh]
    D["other"] = (g(C.ranks(q)) < K) & (np.sign(g(q)) == np.sign(g(D["pa"]))); r, c = D["good"].mean(), D["other"].mean()
    ac = D["act"]; ra, ca_ = D["good"][ac].mean(), D["other"][ac].mean(); sh_ = np.abs(D["pa"]); sh_ = sh_ / sh_.sum(1, keepdims=True); t10 = np.take_along_axis(sh_, D["top"], 1)
    extra = dict(top_active=ac.mean(), act_reappear=ra, act_chance=ca_, act_above=(ra - ca_) / (1 - ca_), eff_features=(1 / (sh_ ** 2).sum(1)).mean(), top10_share=t10.sum(1).mean(), distinct=len(np.unique(D["top"])), mass_reappear=(t10 * D["good"]).sum() / t10.sum(), mass_chance=(t10 * D["other"]).sum() / t10.sum())
    return D, dict(**extra, acc=((D["cls"] == y).mean() + ((m.prob(B)[:, 1] > .5) == y).mean()) / 2, reappear=r, chance=c, above=(r - c) / (1 - c))
VAR = [("plain", 0.)] + [("logit", w) for w in (1., 10.)] + [("cosine", w) for w in (.1, .5, 2.)] + [("contrast", w) for w in (.03, .1, .3, 1.)] + [("swap", 0.)]
if len(sys.argv) > 4: VAR = [(x.split(":")[0], float(x.split(":")[1])) for x in sys.argv[4].split(",")]
if __name__ == "__main__":
    A, B, y, f, grp = C.krono("pilot"); s0, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []
    for sd in range(s0, s0 + ns):
        rng = np.random.default_rng(sd); tr, sc, ca, te = split_groups(grp, rng, [.4, .2, .2, .2])
        for kind, w in VAR:
            t0 = time.time(); m = TNet(A[tr], B[tr], y[tr], sd, kind, w); D, t = agree(m, A[te], B[te], y[te], sd); _, v = agree(m, A[ca], B[ca], y[ca], sd)
            S, V = describe(m, A[sc], B[sc]), describe(m, A[ca], B[ca]); p = fit_learned(S, sd); j = limit_average(by_package(curves(p(V), V["good"]), grp[ca])); sel = p(D) >= (np.inf if j is None else GRID[j])
            d = A.shape[1]; don = A[tr]; every = np.ones((len(te), d), bool); top = np.zeros_like(every); np.put_along_axis(top, D["top"], True, 1)
            E = R.effects(m, A[te], D["cls"], {"top": top, "all": every}, don, np.random.default_rng(sd)); N = np.maximum(sel.sum(1), 1)
            rows.append(dict(seed=sd, kind=kind, w=w, **t, **{"val_" + k: x for k, x in v.items()}, err=((sel & ~D["good"]).sum(1) / N).mean(), good=(sel & D["good"]).sum(1).mean(), beyond=((sel & D["good"]).sum(1) - (sel & D["other"]).sum(1)).mean(),
                             empty=(~sel.any(1)).mean(), active=(sel & D["act"]).sum() / max(sel.sum(), 1), good_act=(sel & D["good"] & D["act"]).sum(1).mean(), beyond_act=((sel & D["good"] & D["act"]).sum(1) - (sel & D["other"] & D["act"]).sum(1)).mean(), influence=E["top"].mean() / E["all"].mean()))
            print(sd, kind, w, f"{time.time() - t0:.0f}s", {k: round(float(x), 3) for k, x in rows[-1].items() if k in ("acc", "reappear", "chance", "above", "good", "beyond", "influence")}, flush=True); pd.DataFrame(rows).to_csv(out + "/detectors.csv", index=False)
