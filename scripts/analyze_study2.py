#!/usr/bin/env python
"""
scripts/analyze_study2.py — Study 2 statistics (PREREGISTRATION v2.0).

Unit of analysis: the WORD PAIR. Scores are averaged over examples, then seeds, then a paired difference is formed per word
pair. Intervals and p values come from the paired t test over word pairs, Holm-corrected per family; the exact sign-flip test
(all 2^n sign patterns, two sided) is a second condition without correction, because its smallest possible p with 8 pairs is
0.008 and it could never pass a correction for 10 tests. In the language study the unit is the language (mean of its three pairs).
Verdicts: supported (Holm p < .05 AND sign-flip p < .05, predicted side); reversed (same, other side); negligible (interval inside
+-0.10); else inconclusive.
  python scripts/analyze_study2.py --results <dir> > results/log_study2.txt
"""
import argparse, glob, hashlib, itertools, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregation as ag, study2_metrics as sm

CORE = ["Attention", "GradL2", "InputXGrad", "IG", "Occlusion"]
RAW = ["sum", "max", "mean"]
CAL = "fisher"
VERSUS = [("max", "sum"), ("max", "mean"), (CAL, "max")]  # worst-case comparisons fixed in the plan


def save(df, name, nd=3):
    t = df.round(nd).to_csv(index=False).strip(); print(f"\n@@ {name} md5={hashlib.md5(t.encode()).hexdigest()}\n{t}", flush=True)


def test(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d); m = d.mean()
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    if n <= 16:
        S = np.array(list(itertools.product([1, -1], repeat=n))); p = float((np.abs(S @ d) / n >= abs(m) - 1e-12).mean())
    else:
        S = np.random.default_rng(0).choice([1, -1], (100000, n)); p = float(((np.abs(S @ d) / n >= abs(m) - 1e-12).sum() + 1) / 100001)
    sd = d.std(ddof=1); pt = float(2 * stats.t.sf(abs(m) / (sd / np.sqrt(n)), n - 1)) if n > 1 and sd > 0 else 1.
    return dict(est=m, lo=m - h, hi=m + h, p=pt, p_flip=p, pos=int((d > 0).sum()), n=n)


def verdicts(df):
    o = np.argsort(df.p.values); q = np.empty(len(df)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, df.p.values[i] * (len(df) - r))); q[i] = run
    df = df.assign(p_holm=q)
    ok = (q < .05) & (df.p_flip < .05)
    df["verdict"] = np.select([ok & (df.est > 0), ok & (df.est < 0), (df.lo > -.1) & (df.hi < .1)], ["supported", "reversed", "negligible"], "inconclusive")
    return df


def cells(T, by, cols):
    """Mean over examples, then seeds."""
    return T.groupby(by + ["seed"])[cols].mean().groupby(by).mean()


def diff(C, col, model, meth, a=1, b=4, unit="pair"):
    x = C.loc[(model, meth)][col].unstack("k"); return (x[a] - x[b])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
    AGG = RAW + [CAL]; have = lambda g: bool(glob.glob(os.path.join(a.results, "**", g, "*", "DONE.json"), recursive=True)); info = []; L = {}
    for g in ("words", "dose", "models", "lang"):
        if not have(g): continue
        L[g], I = sm.load(a.results, g); info.append(I.assign(group=g)); key = ["data", "model", "pair", "k", "seed"]
        L[g] = L[g].merge(I.loc[I.reliance >= .9, key], on=key)  # reliance gate
    I = pd.concat(info); save(I.groupby(["group", "data", "model", "k"]).agg(runs=("run_id", "size"), rel_min=("reliance", "min"), rel_mean=("reliance", "mean"), acc_min=("clean_acc", "min"), acc=("clean_acc", "mean"), n=("n_explained", "sum"), skipped=("skipped", "sum")).reset_index(), "J_gate")
    print("below 0.90:", I[I.reliance < .9].run_id.tolist()); cols = ["cpk", "chit"] + AGG
    lev = []
    for g, T in L.items():
        by = ["data", "model", "method", "k", "pair"]; x = cells(T, by, [c for c in cols if c in T]); lev.append(x.groupby(["data", "model", "method", "k"]).mean().reset_index().assign(group=g))
    save(pd.concat(lev)[["group", "data", "model", "method", "k"] + cols], "J_levels")
    if "words" in L:
        C = cells(L["words"], ["model", "method", "pair", "k"], cols)
        two = ["banglabert", "xlmr"]; M = CORE + ["Rollout", "IG_zero", "IG_mask"]
        R = lambda col, ms: pd.DataFrame([dict(model=m, method=k, **test(diff(C, col, m, k))) for m in two for k in ms])
        save(verdicts(R("cpk", CORE)), "J1_split_cpk"); save(verdicts(R("chit", CORE)), "J2_split_chit"); save(R("cpk", M[5:]).assign(exploratory=1), "J1x_split_cpk_other")
        x = C["cpk"].unstack("k"); save((x[1] - x[4]).unstack("pair").reset_index(), "J1_by_pair")
        # aggregation: gap between one- and four-piece words, and recovery of the worse of the two
        save(verdicts(pd.DataFrame([dict(model=m, method=k, agg=g, **test(diff(C, g, m, k))) for m in two for k in CORE for g in AGG])), "J3_word_gap")
        W = C[AGG].groupby(["model", "method", "pair"]).min(); W = W[W.index.get_level_values("method").isin(CORE)]
        save(W.groupby(["model", "method"]).mean().reset_index(), "J4_worst_levels"); w = W.groupby(["model", "pair"]).mean()
        save(verdicts(pd.DataFrame([dict(model=m, a=g, b=h, **test(w.loc[m][g] - w.loc[m][h])) for m in two for g, h in VERSUS])), "J4_worst_case")
        save(pd.DataFrame([dict(model=m, method=k, a=g, b=h, **test(W.loc[(m, k)][g] - W.loc[(m, k)][h])) for m in two for k in CORE for g, h in VERSUS]), "J4x_by_method")
        one = C[AGG].xs(1, level="k"); save(verdicts(pd.DataFrame([dict(model=m, method=k, **test(one.loc[(m, k)]["max"] - one.loc[(m, k)]["sum"])) for m in two for k in CORE])), "J5_one_piece_max_minus_sum")
        ig = pd.DataFrame([dict(model=m, k=k, versus=b, **test(C.loc[(m, b)].cpk.unstack("k")[k] - C.loc[(m, "IG")].cpk.unstack("k")[k])) for m in two for b in ("IG_zero", "IG_mask") for k in (1, 4)]); save(ig, "J8_ig_baselines")
        if "dose" in L:
            P = L["dose"].pair.unique(); D = cells(pd.concat([L["words"][L["words"].pair.isin(P)], L["dose"]]), ["model", "method", "k", "pair"], cols)
            save(D.groupby(["model", "method", "k"]).mean().reset_index(), "J6_dose")
    if "models" in L:
        C = cells(L["models"], ["model", "method", "pair", "k"], cols); ms = [m for m in ("muril", "bloom") if m in set(L["models"].model)]
        save(verdicts(pd.DataFrame([dict(model=m, method=k, **test(diff(C, "cpk", m, k))) for m in ms for k in CORE])), "J7_models_cpk"); save(verdicts(pd.DataFrame([dict(model=m, method=k, **test(diff(C, "chit", m, k))) for m in ms for k in CORE])), "J7_models_chit")
        W = C[AGG].groupby(["model", "method", "pair"]).min(); W = W[W.index.get_level_values("method").isin(CORE)].groupby(["model", "pair"]).mean(); save(verdicts(pd.DataFrame([dict(model=m, a=g, b=h, **test(W.loc[m][g] - W.loc[m][h])) for m in ms for g, h in VERSUS])), "J7_models_worst_case")
    if "lang" in L:
        C = cells(L["lang"], ["data", "method", "pair", "k"], cols); G = {}
        for col in cols: G[col] = C[col].unstack("k")
        by = lambda s: s.groupby(["method", "data"]).mean()
        save(verdicts(pd.DataFrame([dict(metric=c, method=k, **test(by(G[c][1] - G[c][4]).loc[k])) for c in ("cpk", "chit") for k in CORE])), "J9_languages")
        save(by(G["cpk"][1] - G["cpk"][4]).unstack("data").reset_index(), "J9_by_language")
        W = C[AGG].groupby(["data", "method", "pair"]).min(); W = W[W.index.get_level_values("method").isin(CORE)].groupby("data").mean(); save(W.reset_index(), "J9_worst_levels"); save(verdicts(pd.DataFrame([dict(a=g, b=h, **test(W[g] - W[h])) for g, h in VERSUS])), "J9_worst_case")
    # piece-count bias with no planted word: background texts, tails fitted on one half and tested on the other (both directions)
    rows = []
    for f in glob.glob(os.path.join(a.results, "**", "background.npz"), recursive=True):
        g = f.split(os.sep)[-3]
        if g not in ("words", "models", "lang"): continue
        i = json.load(open(os.path.join(os.path.dirname(f), "DONE.json")))
        if i.get("reliance", 1) < .9: continue  # reliance gate
        d = dict(np.load(f)); T = list(ag.texts(d)); acc = {}
        for meth in CORE:
            V = [(ag.normalise(d[meth][s][pos].astype(float)), w[pos]) for _, s, pos, w in T if len(pos) > 1]
            for h in (0, 1):
                tail = ag.Tail(np.concatenate([v for v, _ in V[h::2]]))
                for v, w in V[1 - h::2]:
                    _, m, z = ag.word_scores(v, w)
                    if (m == 1).all() or (m > 1).all(): continue
                    z[CAL] = ag.fisher(tail, v, w)
                    for n, x in z.items(): acc.setdefault((meth, n), []).append((float(m[np.argmax(x)] > 1), (m > 1).mean()))
        for (meth, n), q in acc.items(): q = np.array(q); rows.append(dict(group=g, data=i["data"], model=i["model"], pair=i["pair"], method=meth, agg=n, top=q[:, 0].mean(), share=q[:, 1].mean()))
    if rows:
        N = pd.DataFrame(rows); N["ratio"] = N.top / N.share; save(N.groupby(["group", "data", "model", "method", "agg"])[["top", "share", "ratio"]].mean().reset_index(), "J12_null_bias")
        q = N.groupby(["group", "data", "model", "pair", "agg"]).ratio.mean().unstack("agg"); out = []
        for g, t in q.groupby("group"):
            if g == "lang": out.append(dict(group=g, model="xlmr", **test((t["max"] - t[CAL]).groupby("data").mean())))
            else: out += [dict(group=g, model=m, **test((u["max"] - u[CAL]))) for m, u in t.groupby("model")]
        save(verdicts(pd.DataFrame(out)), "J12_max_minus_fisher")
    # comprehensiveness on planted-word runs and on real text, relative to Random with the same budget
    comp = []
    for f in glob.glob(os.path.join(a.results, "**", "comp.csv.gz"), recursive=True):
        i = json.load(open(os.path.join(os.path.dirname(f), "DONE.json"))); g = f.split(os.sep)[-3]
        if g not in ("words", "real") or i.get("reliance", 1) < .9: continue  # reliance gate
        c = pd.read_csv(f); c = c.groupby(["method", "agg", "unit"]).agg(comp=("comp", "mean"), pieces=("n_pieces", "mean")).reset_index(); r = c[c.method == "Random"].set_index("unit").comp
        comp.append(c[c.method.isin(CORE) & c["agg"].isin(AGG)].assign(comp=lambda z: z.comp - z.unit.map(r), group=g, data=i["data"], model=i["model"], k=i["k"], seed=i["seed"]))
    if comp: save(pd.concat(comp).groupby(["group", "data", "model", "unit", "method", "agg"])[["comp", "pieces"]].mean().reset_index(), "J10_comprehensiveness")
    # real text: how often is a word of m pieces ranked first, compared with its share; agreement with deleting the word
    rows = []
    for f in glob.glob(os.path.join(a.results, "**", "real", "*", "DONE.json"), recursive=True):
        r = os.path.dirname(f); i = json.load(open(f)); d = dict(np.load(os.path.join(r, "scores.npz"))); cal = ag.fit(dict(np.load(os.path.join(r, "background.npz")))); off = np.concatenate([[0], np.cumsum(d["n_words"])]); acc = {}
        for u in ag.units(d, cal):
            occ = d["word_occ"][off[u["i"]]:off[u["i"] + 1]][u["words"]]; m = u["m"]
            if len(m) < 3 or (m > 1).all() or (m == 1).all(): continue
            tops = {}
            for (k, g), s in [((k, g), s) for (k, g), s in u["scores"].items() if k in CORE and g in AGG] + [(("WordOcclusion", "-"), occ)]:
                b = int(np.argmax(s)); tops[(k, g)] = b; q = acc.setdefault((k, g), []); q.append((float(m[b] > 1), float((m > 1).mean()), float(b == int(np.argmax(occ))), stats.spearmanr(s, occ)[0] if np.ptp(s) and np.ptp(occ) else np.nan))
            for k in CORE: acc.setdefault((k, "sum_vs_max_differs"), []).append((float(tops[(k, "sum")] != tops[(k, "max")]), np.nan, np.nan, np.nan))
        for (k, g), q in acc.items():
            q = np.array(q); rows.append(dict(data=i["data"], model=i["model"], seed=i["seed"], method=k, agg=g, top_multi=q[:, 0].mean(), share_multi=np.nanmean(q[:, 1]) if g != "sum_vs_max_differs" else np.nan, same_top_as_deletion=np.nanmean(q[:, 2]) if g != "sum_vs_max_differs" else np.nan, rho_with_deletion=np.nanmean(q[:, 3]) if g != "sum_vs_max_differs" else np.nan, n=len(q)))
    if rows: save(pd.DataFrame(rows).groupby(["data", "model", "method", "agg"]).mean(numeric_only=True).drop(columns="seed").reset_index(), "J11_real_text")


if __name__ == "__main__": main()
