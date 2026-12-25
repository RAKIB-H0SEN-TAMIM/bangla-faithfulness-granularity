"""
scripts/aggregation.py — from piece scores to word scores.

raw:     sum, max, mean over the pieces of a word.
fisher:  each piece score becomes a tail probability p under the scores of BACKGROUND pieces (held-out texts explained with the
         same model and method); the m pieces of a word are combined with Fisher's method, -2 * sum(log p) against a chi-square
         distribution with 2m degrees of freedom, so a word is not favoured for having more pieces. Score = -log of the result.
Chosen on validation runs among eight corrections (scripts/dev_calibration.py; the rule was fixed before running it).
All piece scores are first divided by their mean absolute value in the text, so that texts are comparable.
"""
import numpy as np
from scipy.stats import chi2
RAW = {"sum": np.add, "max": np.maximum}
BASE = ["sum", "max", "mean"]
M_MAX, MIN_N = 8, 30
NON_METHODS = {"ids", "wid", "off", "ex", "gt", "y", "p", "n_words", "skipped", "word_occ"}


def methods_of(d): return [k for k in d.keys() if k not in NON_METHODS and not np.isnan(d[k]).all()]


def texts(d):
    """Yields (index, slice, positions of real pieces, word index of each piece)."""
    off = list(d["off"]) + [len(d["wid"])]
    for i in range(len(d["off"])):
        s = slice(int(off[i]), int(off[i + 1])); w = d["wid"][s]; yield i, s, np.flatnonzero(w >= 0), w


def word_scores(v, w):
    """v: normalised scores of the real pieces, w: their word index (sorted). -> words, m, {agg: score}"""
    words, start, m = np.unique(w, return_index=True, return_counts=True)
    s = np.add.reduceat(v, start); return words, m, {"sum": s, "max": np.maximum.reduceat(v, start), "mean": s / m}


def normalise(v): return v / (np.abs(v).mean() + 1e-12)


class Tail:
    """log P(score >= x) under background scores: empirical, with an exponential tail above the 95th percentile."""
    def __init__(s, b): s.b = np.sort(b); s.n = len(b); s.q = np.quantile(b, .95); t = b[b > s.q]; s.e = max((t - s.q).mean(), 1e-9) if len(t) else 1e-9
    def __call__(s, x): return np.where(x > s.q, np.log(.05) - (x - s.q) / s.e, np.log((s.n - np.searchsorted(s.b, x, "left") + 1) / (s.n + 2)))


def fisher(tail, v, w):
    start = np.r_[0, np.flatnonzero(np.diff(w)) + 1]; m = np.diff(np.r_[start, len(w)])
    return -chi2.logsf(-2 * np.add.reduceat(tail(v), start), 2 * m)


def fit(bg):
    """{method: {"tail": Tail, agg: (mean by m, sd by m)}} for m = 1..M_MAX (means and sds are used by the development comparison only). A size with fewer than MIN_N background words is pooled with
    its neighbours until MIN_N words are reached."""
    D = {k: np.asarray(bg[k]) for k in bg}; out = {}
    for meth in methods_of(D):
        Ms, G, P = [], {a: [] for a in BASE}, []
        for _, s, pos, w in texts(D):
            if len(pos) < 2: continue
            v = normalise(D[meth][s][pos].astype(float)); _, m, g = word_scores(v, w[pos]); Ms.append(m); P.append(v)
            for a in BASE: G[a].append(g[a])
        Ms = np.concatenate(Ms); out[meth] = {"tail": Tail(np.concatenate(P))}
        for a in BASE:
            g = np.concatenate(G[a]); mu, sd = np.zeros(M_MAX + 1), np.ones(M_MAX + 1)
            for m in range(1, M_MAX + 1):
                for r in range(0, 50):
                    q = (Ms >= m - r) & (Ms <= m + r) if m < M_MAX else Ms >= m - r
                    if q.sum() >= MIN_N: break
                mu[m], sd[m] = g[q].mean(), g[q].std() + 1e-9
            out[meth][a] = (mu, sd)
    return out


def units(d, cal=None, only=None):
    """Per text: words, number of pieces m, and word scores for every method x aggregation (raw and Fisher)."""
    D = {k: np.asarray(d[k]) for k in d}; meth = [x for x in methods_of(D) if only is None or x in only]
    for i, s, pos, w in texts(D):
        S = {}
        for k in meth:
            words, m, g = word_scores(normalise(D[k][s][pos].astype(float)), w[pos])
            if k == "Random":  # one uniform draw per word at every aggregation
                S[(k, "max")] = D[k][s][pos][np.unique(w[pos], return_index=True)[1]].astype(float); continue
            if cal: S[(k, "fisher")] = fisher(cal[k]["tail"], normalise(D[k][s][pos].astype(float)), w[pos])
            for a in BASE:
                S[(k, a)] = g[a]
        yield dict(i=i, ex=D["ex"][i], ids=D["ids"][s].tolist(), wid=w, words=words, m=m, gt=int(D["gt"][i]), y=int(D["y"][i]), p=float(D["p"][i]), scores=S)
