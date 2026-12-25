"""Development only (validation runs): compare ways of correcting a word score for its number of pieces.
Rule fixed before running: keep the candidate with the highest worst case of 1 and 4 pieces, averaged over the two models and the
five core methods. Null bias (background texts, fitted on one half, tested on the other) is reported beside it."""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregation as ag
CORE = ["Attention", "GradL2", "InputXGrad", "IG", "Occlusion"]


class Tail:
    """log survival of a score under background scores: empirical, with an exponential tail above the 95th percentile."""
    def __init__(s, b): s.b = np.sort(b); s.n = len(b); s.q = np.quantile(b, .95); t = b[b > s.q]; s.e = max((t - s.q).mean(), 1e-9) if len(t) else 1e-9
    def __call__(s, x): return np.where(x > s.q, np.log(.05) - (x - s.q) / s.e, np.log((s.n - np.searchsorted(s.b, x, "left") + 1) / (s.n + 2)))


def sidak(lp, m): return -np.where(lp < -20, lp + np.log(m), np.log(-np.expm1(m * np.log1p(-np.exp(np.minimum(lp, -1e-12))))))


def background(bg, meth, half=None):
    P, F, G, M = [], [], [], []
    for i, s, pos, w in ag.texts(bg):
        if len(pos) < 2 or (half is not None and i % 2 != half): continue
        v = ag.normalise(bg[meth][s][pos].astype(float)); _, m, g = ag.word_scores(v, w[pos]); P.append(v); F.append(np.r_[True, np.diff(w[pos]) != 0]); G.append(g["max"]); M.append(m)
    P, F, G, M = map(np.concatenate, (P, F, G, M)); W = {}
    for m in range(1, ag.M_MAX + 1):
        for r in range(50):
            q = (M >= m - r) & (M <= m + r)
            if q.sum() >= 100: break
        W[m] = Tail(G[q])
    return dict(all=Tail(P), first=Tail(P[F]), cont=Tail(P[~F]) if (~F).sum() >= 100 else Tail(P), word=W)


def candidates(v, w, T, cal):
    words, m, g = ag.word_scores(v, w); st = np.r_[0, np.cumsum(m)[:-1]]; f = np.zeros(len(v), bool); f[st] = True; lp = T["all"](v); lq = np.where(f, T["first"](v), T["cont"](v)); c = np.minimum(m, ag.M_MAX)
    z = stats.norm.isf(np.exp(np.maximum(lp, -700))); S = dict(g)
    for a in ag.BASE: S["z_" + a] = (g[a] - cal[a][0][c]) / cal[a][1][c]
    S["sidak"] = sidak(np.minimum.reduceat(lp, st), m); S["sidak_pos"] = sidak(np.minimum.reduceat(lq, st), m)
    S["stouffer"] = np.add.reduceat(z, st) / np.sqrt(m); S["fisher"] = -stats.chi2.logsf(-2 * np.add.reduceat(lp, st), 2 * m); S["wordtail"] = -np.array([float(T["word"][k](np.array([x]))[0]) for x, k in zip(g["max"], c)])
    return words, m, S


def main(root):
    R, N = [], []
    for f in sorted(glob.glob(os.path.join(root, "**", "dev", "*", "DONE.json"), recursive=True)):
        r = os.path.dirname(f); n = os.path.basename(r).split("_"); model, pair, k = n[1], n[2], int(n[3][1:]); d = dict(np.load(r + "/scores.npz")); bg = dict(np.load(r + "/background.npz"))
        for meth in CORE:
            T, cal = background(bg, meth), ag.fit({x: bg[x] for x in bg if x in ag.NON_METHODS or x == meth})[meth]
            for i, s, pos, w in ag.texts(d):
                words, m, S = candidates(ag.normalise(d[meth][s][pos].astype(float)), w[pos], T, cal); W = len(words)
                if W > 1: R.append(dict(model=model, method=meth, pair=pair, k=k, **{a: (float(words[np.argmax(x)] == d["gt"][i]) - 1 / W) / (1 - 1 / W) for a, x in S.items()}))
            H = background(bg, meth, 0); sub = np.arange(len(bg["off"])) % 2 == 0; ends = np.r_[bg["off"][1:], len(bg["wid"])]; ix = np.concatenate([np.arange(a, b) for a, b, q in zip(bg["off"], ends, sub) if q]); ln = (ends - bg["off"])[sub]
            cal = ag.fit(dict(wid=bg["wid"][ix], off=np.r_[0, np.cumsum(ln)[:-1]], **{meth: bg[meth][ix]}))[meth]
            for i, s, pos, w in ag.texts(bg):
                if i % 2 == 0 or len(pos) < 2: continue
                words, m, S = candidates(ag.normalise(bg[meth][s][pos].astype(float)), w[pos], H, cal)
                if (m > 1).any() and (m == 1).any(): N.append(dict(model=model, method=meth, share=(m > 1).mean(), share3=(m > 2).mean(), **{a: float(m[np.argmax(x)] > 1) for a, x in S.items()}, **{a + "|3": float(m[np.argmax(x)] > 2) for a, x in S.items()}))
    R, N = pd.DataFrame(R), pd.DataFrame(N); A = [c for c in R if c not in ("model", "method", "pair", "k")]; L = R.groupby(["model", "method", "pair", "k"])[A].mean().groupby(["model", "method", "k"]).mean(); W = L.groupby(["model", "method"]).min()
    print(L.round(3).T.to_csv()); print(W.round(3).T.to_csv()); q = N.groupby(["model"]).mean(numeric_only=True)
    print(pd.DataFrame(dict(worst=W.mean(), worst_bb=W.loc["banglabert"].mean(), worst_xlmr=W.loc["xlmr"].mean(), k1=L.xs(1, level="k").mean(), k4=L.xs(4, level="k").mean(), null2_bb=q[A].loc["banglabert"] / q.share.loc["banglabert"], null2_xlmr=q[A].loc["xlmr"] / q.share.loc["xlmr"], null3_xlmr=q[[a + "|3" for a in A]].loc["xlmr"].set_axis(A) / q.share3.loc["xlmr"])).round(3).to_csv())


if __name__ == "__main__": main(sys.argv[1])
