#!/usr/bin/env python
"""
scripts/analyze_v12.py — statistics for PREREGISTRATION v1.1 + amendment v1.2. Replaces analyze_phase4.py for v1.2 runs.

  python scripts/analyze_v12.py --results <dir> [<dir> ...] --out <tables dir> [--B 10000]
Finds every <...>/<group>/<run_id>/DONE.json below the given dirs. Every table is computed from run files.
Bootstrap: seeds are resampled, then examples within each drawn seed; percentile 95% CI; two-sided p floored at 2/B.
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr

CONF = ["Attention", "GradL2", "InputXGrad", "IG"]
ALL5 = CONF + ["LIME", "Random"]; NM = len(ALL5)
AGG = ["word_sum", "word_max", "word_mean"]
GR = ["subword"] + AGG
CONTR = {"cross_tokenizer": (("banglabert", "cross"), ("xlmr", "cross")),
         "within_banglabert": (("banglabert", "cross"), ("banglabert", "bb_high")),
         "within_xlmr": (("xlmr", "xlmr_low"), ("xlmr", "cross"))}
MARGIN = 0.10


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); a = np.empty(n); run = 0
    for i, j in enumerate(o):
        run = max(run, (n - i) * p[j]); a[j] = min(1.0, run)
    return a


def draw_seeds(seeds, B, rng):
    return rng.integers(0, len(seeds), (B, len(seeds)))


def boot(D, seeds, sd, rng):
    """D: seed -> (n, c) array. sd: (B, S) seed draws. Returns (B, c) means of the pooled resampled rows."""
    B, S = sd.shape; c = D[seeds[0]].shape[1]; tot = np.zeros((B, c)); w = np.zeros((B, 1))
    for i, s in enumerate(seeds):
        X = D[s]; n = len(X); cnt = (sd == i).sum(1); m = int(cnt.sum())
        if not m:
            continue
        sums = np.empty((m, c))
        for a in range(0, m, 4000):
            e = min(m, a + 4000); sums[a:e] = X[rng.integers(0, n, (e - a, n))].sum(1)
        np.add.at(tot, np.repeat(np.arange(B), cnt), sums); w[:, 0] += cnt * n
    return tot / w


def summ(pt, st, B):
    lo, hi = np.percentile(st, [2.5, 97.5]); p = max(2 / B, min(1.0, 2 * min((st <= 0).mean(), (st >= 0).mean())))
    return dict(est=pt, lo=lo, hi=hi, p=p)


def two_sample(A, C, f, B, rng):
    seeds = sorted(set(A) & set(C)); sd = draw_seeds(seeds, B, rng)
    pool = lambda D: np.vstack([D[s] for s in seeds]).mean(0, keepdims=True)
    return summ(float(f(pool(A), pool(C))[0]), f(boot(A, seeds, sd, rng), boot(C, seeds, sd, rng)), B)


def by_pairs(Ds, B, rng):
    """Ds: list (one per word pair) of dict seed -> (n, 1) paired differences. Mean over pairs (pairs fixed)."""
    pts, sts = [], []
    for D in Ds:
        seeds = sorted(D); pts.append(np.vstack([D[s] for s in seeds]).mean()); sts.append(boot(D, seeds, draw_seeds(seeds, B, rng), rng)[:, 0])
    return summ(float(np.mean(pts)), np.mean(sts, 0), B), pts, sts


def verdict(r, same_sign):
    if r["p_holm"] < 0.05 and r["lo"] > 0 and same_sign: return "supported"
    if r["lo"] >= -MARGIN and r["hi"] <= MARGIN: return "no meaningful effect"
    if r["p_holm"] < 0.05 and r["hi"] < 0: return "opposite direction"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min_clean", type=float, default=0.0, help="sensitivity: drop primary/control runs with lower clean test accuracy"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed); B = a.B
    runs = {}
    for d in a.results:
        for p in glob.glob(os.path.join(d, "**", "DONE.json"), recursive=True):
            r = os.path.dirname(p); runs.setdefault((os.path.basename(os.path.dirname(r)), os.path.basename(r)), r)

    if a.min_clean:
        bad = [k for k, r in runs.items() if k[0] != "secondary" and json.load(open(os.path.join(r, "reliance.json")))["clean_test_acc"] < a.min_clean]
        print("dropped for low clean accuracy:", bad); [runs.pop(k) for k in bad]

    def rd(group, f):
        out = []
        for (g, rid), r in sorted(runs.items()):
            if g == group:
                try: out.append(pd.read_csv(os.path.join(r, f)))
                except (pd.errors.EmptyDataError, FileNotFoundError): print("[WARN] empty or missing", g, rid, f)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    def save(df, name, nd=3):
        df.to_csv(os.path.join(a.out, name + ".csv"), index=False)
        txt = df.round(nd).to_csv(index=False).strip()   # the md5 lets a table copied from the log be checked exactly
        print(f"\n@@ {name} md5={hashlib.md5(txt.encode()).hexdigest()}\n{txt}", flush=True)

    rel = pd.DataFrame([json.load(open(os.path.join(r, "reliance.json"))) | {"group": g} for (g, _), r in sorted(runs.items()) if g != "secondary"])
    gt = pd.concat([rd("primary", "gt_metrics.csv.gz").assign(group="primary"), rd("control", "gt_metrics.csv.gz").assign(group="control")], ignore_index=True)
    # the primary xlmr/xlmr_low runs ARE the control's xlmr/c1/native cell
    alias = lambda d: pd.concat([d, d[(d.model == "xlmr") & (d.cond == "xlmr_low")].assign(cond="c1", group="control")], ignore_index=True)
    rel, gt = alias(rel), alias(gt)
    gt["chit"] = ((gt.first_rank == 1) - gt.k / gt.N) / (1 - gt.k / gt.N); gt.loc[gt.N <= gt.k, "chit"] = np.nan
    gt["hit"] = (gt.first_rank == 1).astype(float)

    # ---------------------------------------------------------------- gate
    mism = []
    R = rel.set_index(["group", "model", "cond", "seg", "seed"]).reliance.to_dict()
    for s in sorted(rel.seed.unique()):
        for n, (x, y) in CONTR.items():
            u, v = R.get(("primary", *x, "native", s)), R.get(("primary", *y, "native", s))
            if u is not None and v is not None and abs(u - v) > .05: mism.append((n, int(s), round(abs(u - v), 3)))
        for m in ["banglabert", "xlmr"]:
            for c in ["c1", "c2", "c3"]:
                u, v = R.get(("control", m, c, "native", s)), R.get(("control", m, c, "split", s))
                if u is not None and v is not None and abs(u - v) > .05: mism.append((f"control {m} {c}", int(s), round(abs(u - v), 3)))
    nr = {g: sum(1 for k in runs if k[0] == g) for g in ["primary", "control", "secondary"]}
    print("@@ GATE", "PASS" if rel.reliance.min() >= .9 and not mism else "FAIL", "| runs", nr, "| below 0.90:",
          rel[rel.reliance < .9][["run_id", "reliance"]].round(3).values.tolist(), "| mismatched:", mism)
    save(rel.groupby(["group", "cond", "model", "seg", "pieces"]).agg(n=("seed", "count"), rel_min=("reliance", "min"), rel_mean=("reliance", "mean"),
         rel_max=("reliance", "max"), clean_acc=("clean_test_acc", "mean"), clean_sd=("clean_test_acc", "std"), elig=("n_eligible", "mean"), reliant=("n_reliant", "mean")).reset_index(), "T1_gate", 3)

    # ---------------------------------------------------------------- descriptives
    for met in ["cp_at_k", "chit", "c_cover", "p_at_k", "hit"]:
        t = gt.groupby(["group", "cond", "model", "seg", "gran", "method", "seed"])[met].mean().groupby(level=list(range(6))).agg(["mean", "std"]).reset_index()
        t["v"] = t["mean"].map("{:.3f}".format) + "±" + t["std"].map("{:.3f}".format)
        save(t.pivot_table(index=["group", "cond", "model", "seg", "gran"], columns="method", values="v", aggfunc="first").reset_index(), "T2_" + met)
    print("undefined (N<=k):", int(gt.cp_at_k.isna().sum()), "rows")

    def arr(g, cols, val, idx="ex", key="gran"):
        return {s: X for s, h in g.groupby("seed") if len(X := h.pivot_table(index=idx, columns=key, values=val).reindex(columns=cols).dropna().to_numpy())}

    # ---------------------------------------------------------------- H1 / H2 (primary)
    P = gt[gt.group == "primary"]; sel = lambda x, m: P[(P.model == x[0]) & (P.cond == x[1]) & (P.method == m)]
    h1, h2 = [], []
    if nr["primary"]:
        for n, (x, y) in CONTR.items():
            blk = []
            for m in CONF:
                A, C = arr(sel(x, m), GR, "cp_at_k"), arr(sel(y, m), GR, "cp_at_k")
                blk.append(dict(contrast=n, method=m, **two_sample(A, C, lambda u, v: u[:, 0] - v[:, 0], B, rng)))
                for j, g in enumerate(AGG, 1):
                    h2.append(dict(contrast=n, method=m, agg=g, **two_sample(A, C, lambda u, v: (u[:, 0] - v[:, 0]) - (u[:, j] - v[:, j]), B, rng)))
            for r, q in zip(blk, holm([r["p"] for r in blk])): r["p_holm"] = q; r["sig_pos"] = bool(q < .05 and r["lo"] > 0)
            h1 += blk
        for r, q in zip(h2, holm([r["p"] for r in h2])): r["p_holm"] = q; r["closes"] = bool(q < .05 and r["lo"] > 0)
        H1, H2 = pd.DataFrame(h1), pd.DataFrame(h2); save(H1, "T4_H1"); save(H2, "T5_H2")
        # registered sensitivity analysis (v1.1 section 6): only examples that are reliant in both runs of the pair
        rows = []
        for n, (x, y) in CONTR.items():
            for m in CONF:
                w1, w2 = (sel(z_, m)[lambda d: d.gran == "subword"].set_index(["seed", "ex"]).cp_at_k for z_ in (x, y))
                d = (w1 - w2).dropna(); D = {s_: h.to_numpy()[:, None] for s_, h in d.groupby(level="seed")}
                r, _, _ = by_pairs([D], B, rng); rows.append(dict(contrast=n, method=m, **r, n=len(d)))
        save(pd.DataFrame(rows), "T4b_H1_paired_sensitivity")
        ok = [m for m in CONF if (z := H1[H1.method == m].set_index("contrast").sig_pos)["cross_tokenizer"] and (z["within_banglabert"] or z["within_xlmr"])]
        print("H1:", "SUPPORTED " + str(ok) if ok else "NOT SUPPORTED", "| H2:", "SUPPORTED" if H2.closes.any() else "NOT SUPPORTED",
              "| sum inflation:", [(c, m) for (c, m), g in H2.groupby(["contrast", "method"]) if (q := g.set_index("agg").closes)["word_sum"] and not q["word_mean"]])

    # ---------------------------------------------------------------- control
    K = gt[gt.group == "control"]
    if nr["control"]:
        def paired(m, meth, c, fn, methcol=None):
            """seed -> (n,1) array of fn(native row, split row), examples reliant in both runs"""
            g = K[(K.model == m) & (K.method == meth) & (K.cond == c)]; out = {}
            for s, h in g.groupby("seed"):
                w = h.pivot_table(index="ex", columns=["seg", "gran"], values=["cp_at_k", "chit"]).dropna()
                if len(w) and {"native", "split"} <= set(h.seg): out[s] = fn(w).to_numpy()[:, None]
            return out
        def fam(fn, items, name, holm_n=None, v=True):
            rows = []
            for m, meth, extra in items:
                Ds = [paired(m, meth, c, lambda w, e=extra: fn(w, e)) for c in ["c1", "c2", "c3"]]
                r, pts, sts = by_pairs(Ds, B, rng)
                q = [np.percentile(z, [2.5, 97.5]) for z in sts]
                rows.append(dict(model=m, method=meth, **({"agg": extra} if extra else {}), **r, **{f"c{i+1}": pts[i] for i in range(3)},
                                 **{f"c{i+1}_ci": f"[{q[i][0]:.3f} {q[i][1]:.3f}]" for i in range(3)}, n=sum(len(x) for D in Ds for x in D.values())))
            for r, q in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = q
                if v: r["verdict"] = verdict(r, len({np.sign(r[c]) for c in ["c1", "c2", "c3"]}) == 1)
            save(pd.DataFrame(rows), name); return rows
        six = [(m, k, None) for m in ["banglabert", "xlmr"] for k in CONF]
        fam(lambda w, e: w["cp_at_k", "native", "subword"] - w["cp_at_k", "split", "subword"], six, "C1_H1c_cPk")
        fam(lambda w, e: w["chit", "native", "subword"] - w["chit", "split", "subword"], six, "C2_H1c_cHit1")
        ag = [(m, k, g) for m, k, _ in six for g in AGG]
        fam(lambda w, e: (w["cp_at_k", "native", "subword"] - w["cp_at_k", "split", "subword"]) - (w["cp_at_k", "native", e] - w["cp_at_k", "split", e]), ag, "C3_H2c_gap_closed")
        fam(lambda w, e: w["cp_at_k", "native", e] - w["cp_at_k", "split", e], ag + [(m, "LIME", "word_sum") for m in ["banglabert", "xlmr"]], "C4_word_level_native_minus_split")
        # same words, same number of pieces, different model
        rows = []
        for sg in ["native", "split"]:
            for meth in CONF:
                for met in ["cp_at_k", "chit"]:
                    st, pt = [], []
                    for c in ["c1", "c2", "c3"]:
                        g = K[(K.cond == c) & (K.seg == sg) & (K.method == meth)]
                        A, C = (arr(g[g.model == m], ["subword"], met) for m in ["banglabert", "xlmr"])
                        seeds = sorted(set(A) & set(C)); sd = draw_seeds(seeds, B, rng)
                        st.append(boot(A, seeds, sd, rng)[:, 0] - boot(C, seeds, sd, rng)[:, 0]); pt.append(np.vstack([A[s] for s in seeds]).mean() - np.vstack([C[s] for s in seeds]).mean())
                    rows.append(dict(seg=sg, method=meth, metric=met, **summ(np.mean(pt), np.mean(st, 0), B)))
        save(pd.DataFrame(rows), "C5_banglabert_minus_xlmr")

        # ------------------------------------------------------------ piece use
        pc = pd.concat([rd("control", "pieces.csv.gz").assign(group="control"), rd("primary", "pieces.csv.gz").assign(group="primary")], ignore_index=True)
        pc = pc[pc.pieces > 1].copy(); num = lambda c: np.array([[float(v) for v in str(z).split()] for z in pc[c]])
        keep, drop = num("p_keep_one"), num("p_drop_one"); suf = keep > .5
        pc["n_suf"] = suf.sum(1); pc["any_suf"] = pc.n_suf > 0; pc["no_word"] = pc.p_no_word < .5; pc["one_nec"] = (drop < .5).any(1)
        for j in range(4): pc[f"suf{j+1}"] = suf[:, j]
        save(pc.groupby(["group", "cond", "model"]).agg(n=("ex", "size"), flips_back_without_word=("no_word", "mean"), any_single_piece_suffices=("any_suf", "mean"), mean_n_suffice=("n_suf", "mean"),
             any_single_piece_necessary=("one_nec", "mean"), suf1=("suf1", "mean"), suf2=("suf2", "mean"), suf3=("suf3", "mean"), suf4=("suf4", "mean")).reset_index(), "C6_piece_use", 3)
        q = gt[(gt.gran == "subword") & (gt.k == 4) & ~((gt.cond == "c1") & (gt.group == "control") & (gt.seg == "native")) & gt.method.isin(CONF + ["Random"])].merge(
            pc[["group", "run_id", "ex", "n_suf"] + [f"suf{j}" for j in range(1, 5)]], on=["group", "run_id", "ex"])
        rk = np.array([[int(v) for v in z.split()] for z in q.gt_ranks]); S = q[[f"suf{j}" for j in range(1, 5)]].to_numpy(bool)
        q["best_piece"] = rk.argmin(1) + 1; q["best_suf"] = S[np.arange(len(q)), rk.argmin(1)]; q["base_suf"] = S.mean(1)
        inn = rk <= 4; q["rec_suf"] = np.where(S.any(1), (inn & S).sum(1) / np.maximum(1, S.sum(1)), np.nan); q["rec_not"] = np.where((~S).any(1), (inn & ~S).sum(1) / np.maximum(1, (~S).sum(1)), np.nan)
        for j in range(4): q[f"r{j+1}"] = inn[:, j]
        z = q[(q.n_suf > 0) & (q.n_suf < 4)]
        save(z.groupby(["group", "cond", "model", "method"]).agg(n=("ex", "size"), best_ranked_piece_suffices=("best_suf", "mean"), chance=("base_suf", "mean"), top4_recall_of_sufficient=("rec_suf", "mean"), top4_recall_of_other=("rec_not", "mean")).reset_index(), "C7_method_vs_piece_use", 3)
        save(q.groupby(["group", "cond", "model", "method"])[["r1", "r2", "r3", "r4"]].mean().reset_index(), "C8_top4_recall_by_piece_position", 3)

    # ---------------------------------------------------------------- H3
    cp = pd.concat([rd("primary", "comp.csv.gz").assign(group="primary"), rd("control", "comp.csv.gz").assign(group="control")], ignore_index=True); cp = alias(cp)
    if len(cp):
        ao = cp[(cp.op == "delete") & cp.method.isin(ALL5)].groupby(["group", "model", "cond", "seg", "seed", "ex", "gran", "method"]).comp.mean().unstack("method")
        ao = ao.sub(ao["Random"], axis=0)
        g5 = gt[gt.method.isin(ALL5)].pivot_table(index=["group", "model", "cond", "seg", "seed", "ex", "gran"], columns="method", values="cp_at_k")
        J = g5[ALL5].join(ao[ALL5], rsuffix="_ao").dropna(); means = J.groupby(level=["group", "cond", "model", "seg", "gran"]).mean()
        tau = lambda M: np.array([kendalltau(r[:NM], r[NM:])[0] for r in M])
        BT = max(1000, B // 5); rows = []; bank = {}
        for key in means.index:
            g, c, m, sg, gr = key; X = J.xs((g, m, c, sg), level=[0, 1, 2, 3]).xs(gr, level="gran")
            D = {s: h.to_numpy() for s, h in X.groupby(level="seed")}; seeds = sorted(D)
            st = tau(boot(D, seeds, draw_seeds(seeds, BT, rng), rng)); bank[key] = (tau(means.loc[[key]].to_numpy())[0], st)
            rows.append(dict(group=g, cond=c, model=m, seg=sg, gran=gr, tau=bank[key][0], lo=np.nanpercentile(st, 2.5), hi=np.nanpercentile(st, 97.5),
                             **{f"aopc_{k}": means.loc[key][k + "_ao"] for k in CONF + ["LIME"]}))
        save(pd.DataFrame(rows), "T6a_tau_by_condition", 3)
        rows = []
        for gr in GR:
            for n, (x, y) in CONTR.items():
                k1, k2 = ("primary", x[1], x[0], "native", gr), ("primary", y[1], y[0], "native", gr)
                if k1 in bank and k2 in bank: d = bank[k1][1] - bank[k2][1]; rows.append(dict(contrast=n, gran=gr, diff=bank[k1][0] - bank[k2][0], lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5)))
            for m in ["banglabert", "xlmr"]:
                ks = [(("control", c, m, "native", gr), ("control", c, m, "split", gr)) for c in ["c1", "c2", "c3"]]
                if all(u in bank and v in bank for u, v in ks):
                    d = np.mean([bank[u][1] - bank[v][1] for u, v in ks], 0); rows.append(dict(contrast=f"control_{m}", gran=gr, diff=np.mean([bank[u][0] - bank[v][0] for u, v in ks]), lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5)))
        save(pd.DataFrame(rows), "T6_H3", 3)

    # ---------------------------------------------------------------- secondary
    if nr["secondary"]:
        perf = pd.DataFrame([json.load(open(os.path.join(r, "performance.json"))) | dict(zip(["model", "dataset", "seed"], [rid.split("_")[0], "_".join(rid.split("_")[1:-1]), rid.split("_s")[-1]])) for (g, rid), r in sorted(runs.items()) if g == "secondary"])
        save(perf.groupby(["model", "dataset"])[["test_acc", "test_macro_f1"]].agg(["mean", "std"]).pipe(lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1)).reset_index(), "S1_performance", 3)
        cs = rd("secondary", "comp.csv.gz"); M4 = CONF + ["LIME"]
        ao = cs[cs.op == "delete"].groupby(["model", "dataset", "seed", "ex", "gran", "method"]).comp.mean().unstack("method"); ao = ao[M4].sub(ao["Random"], axis=0)
        save(ao.groupby(level=["model", "dataset", "gran"]).mean().reset_index(), "S2_aopc_minus_random")
        rows = []; fr = []
        fe = cs.groupby(["model", "dataset", "seed", "ex"]).fertility.first()
        for (m, d), h in ao.groupby(level=["model", "dataset"]):
            h = h.droplevel(["model", "dataset"])
            for g in AGG:
                W = h.xs("subword", level="gran").join(h.xs(g, level="gran"), rsuffix="_w").dropna()
                D = {s: x.to_numpy() for s, x in W.groupby(level="seed")}; seeds = sorted(D); BT = max(1000, B // 5)
                t4 = lambda M: np.array([kendalltau(r[:NM - 1], r[NM - 1:])[0] for r in M]); st = t4(boot(D, seeds, draw_seeds(seeds, BT, rng), rng))
                rows.append(dict(model=m, dataset=d, agg=g, tau=t4(W.mean().to_numpy()[None])[0], lo=np.nanpercentile(st, 2.5), hi=np.nanpercentile(st, 97.5)))
                if g == "word_sum":
                    t = t4(W.to_numpy()); fr.append(pd.DataFrame(dict(model=m, dataset=d, ex=W.index.get_level_values("ex"), dis=1 - np.nan_to_num(t), fert=fe.loc[m, d].reindex(W.index).to_numpy())))
        save(pd.DataFrame(rows), "S3_ranking_agreement", 3)
        F = pd.concat(fr).groupby(["model", "dataset", "ex"])[["dis", "fert"]].mean().reset_index(); rows = []   # one row per example (seeds averaged)
        for (m, d), g in F.groupby(["model", "dataset"]):
            X = g[["fert", "dis"]].to_numpy(); bs = [spearmanr(*X[rng.integers(0, len(X), len(X))].T)[0] for _ in range(2000)]
            rows.append(dict(model=m, dataset=d, rho=spearmanr(*X.T)[0], lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=len(X), mean_fert=X[:, 0].mean(), mean_dis=X[:, 1].mean()))
        save(pd.DataFrame(rows), "S4_fertility_disagreement", 3)


if __name__ == "__main__":
    main()
