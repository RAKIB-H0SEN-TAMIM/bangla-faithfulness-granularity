#!/usr/bin/env python
"""Turns the printed output of analyze_study2.py into the journal paper's Study 2 tables and figures.
  python scripts/make_journal_assets.py --log results/log_study2_part1.txt results/log_study2_part2.txt --out journal
Every table in the log carries an md5, which is checked before use. Tables of groups that are not in the log are skipped; a table in a later log replaces the same table of an earlier one."""
import argparse, hashlib, io, json, os, re
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
a = argparse.ArgumentParser(); a.add_argument("--log", required=True, nargs="+"); a.add_argument("--out", required=True); a.add_argument("--study2"); a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
T = {}
for name, h, body in re.findall(r"@@ (\w+) md5=(\w+)\n(.*?)(?=\n\n|\n@@|\nbelow|\Z)", "\n\n".join(open(x, encoding="utf-8").read() for x in a.log), re.S):
    body = body.strip(); assert hashlib.md5(body.encode()).hexdigest() == h, f"{name}: md5 mismatch"; T[name] = pd.read_csv(io.StringIO(body))
print(sorted(T))
M = ["Attention", "GradL2", "InputXGrad", "IG", "Occlusion"]; AG = ["sum", "max", "mean", "fisher"]
NM = {"Attention": "Attention", "GradL2": "GradL2", "InputXGrad": "I$\\times$G", "IG": "IG", "Occlusion": "Occlusion", "Rollout": "Rollout", "IG_zero": "IG, zero vector", "IG_mask": "IG, mask token"}
MD = {"banglabert": "BanglaBERT", "xlmr": "XLM-R", "muril": "MuRIL", "bloom": "BLOOM-560m"}; AN = {"sum": "sum", "max": "maximum", "mean": "mean", "fisher": "Fisher"}
def f(x, n=2):  # half-up on the logged 3 decimals; no "-0.00"
    d = Decimal(str(round(float(x), 6))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP); return ("$-$" if d < 0 else "") + f"{abs(d):.{n}f}"
ci = lambda r: f"{f(r.est)} [{f(r.lo)}, {f(r.hi)}]"
ph = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}" if p < .1 else f"{p:.2f}"
def w(n, L): open(os.path.join(a.out, n), "w", encoding="utf-8").write("\n".join(L) + "\n")

SG = {"supported": "$^{+}$", "reversed": "$^{-}$", "negligible": "$^{0}$", "inconclusive": ""}
def effects(t1, t2, out):
    """Effect of splitting on cP@k and cHit@1, one row per model x method."""
    if t1 not in T: return
    L = []; q = T[t2].set_index(["model", "method"])
    for i, r in enumerate(T[t1].itertuples()):
        s = q.loc[(r.model, r.method)]; first = r.method == M[0]
        if first and L: L.append("\\midrule")
        if first: L.append("\\multicolumn{7}{@{}l}{\\emph{" + MD[r.model] + "}} \\\\")
        L.append(" & ".join([NM[r.method], ci(r) + SG[r.verdict], f"{r.pos}/{r.n}", ph(r.p_holm), ci(s) + SG[s.verdict], f"{s.pos}/{s.n}", ph(s.p_holm)]) + " \\\\")
    w(out, L)
effects("J1_split_cpk", "J2_split_chit", "tab_s2_effects.tex"); effects("J7_models_cpk", "J7_models_chit", "tab_s2_models.tex")

# levels of every score, one- and four-piece words
if "C_models_levels" in T: T["J_levels"] = pd.concat([T["J_levels"], T["C_models_levels"].assign(group="models", data="bdshs")], ignore_index=True)
if "C_lang_levels" in T: T["J_levels"] = pd.concat([T["J_levels"], T["C_lang_levels"].assign(group="lang", data="mean", model="xlmr")], ignore_index=True)
def levels(group, models, out, data="bdshs", rows=M):
    d = T["J_levels"]; d = d[(d.group == group) & (d.data == data)]
    if not len(d): return
    d = d.set_index(["model", "method", "k"]); L = []
    for m in models:
        if L: L.append("\\midrule")
        for i, k in enumerate(rows):
            x, y = d.loc[(m, k, 1)], d.loc[(m, k, 4)]
            L.append(" & ".join([MD[m] if i == 0 else "", NM[k], f(x.cpk), f(y.cpk), f(y.chit)] + [f(x[g]) for g in AG] + [f(y[g]) for g in AG]) + " \\\\")
    w(out, L)
levels("words", ["banglabert", "xlmr"], "tab_s2_levels.tex", rows=M + ["IG_zero", "IG_mask", "Rollout"]); levels("models", [m for m in ("muril", "bloom") if m in set(T["J_levels"].model)], "tab_s2_levels_models.tex")
if "C_lang_levels" in T: levels("lang", ["xlmr"], "tab_s2_levels_lang.tex", data="mean")

# word scores: worst case of one and four pieces, and bias on texts with no planted word
B = T["J12_null_bias"]; W = T["J4_worst_levels"].set_index(["model", "method"]); L = []
for m in ["banglabert", "xlmr"]:
    b = B[(B.group == "words") & (B.model == m)].set_index(["method", "agg"]).ratio
    if L: L.append("\\midrule")
    for i, k in enumerate(M): L.append(" & ".join([MD[m] if i == 0 else "", NM[k]] + [f(W.loc[(m, k)][g]) for g in AG] + [f(b[(k, g)]) for g in AG]) + " \\\\")
    L.append(" & ".join(["", "\\emph{Average}"] + ["\\emph{" + f(np.mean([W.loc[(m, k)][g] for k in M])) + "}" for g in AG] + ["\\emph{" + f(np.mean([b[(k, g)] for k in M])) + "}" for g in AG]) + " \\\\")
w("tab_s2_wordscores.tex", L)
L = []; LAB = {("max", "sum"): "maximum $-$ sum", ("max", "mean"): "maximum $-$ mean", ("fisher", "max"): "Fisher $-$ maximum"}
for t, u in [("J4_worst_case", None), ("J7_models_worst_case", None), ("J9_worst_case", "XLM-R, 8 languages")]:
    if t not in T: continue
    for i, r in enumerate(T[t].itertuples()):
        if i % 3 == 0 and L: L.append("\\midrule")
        L.append(" & ".join([(u or MD[r.model]) if i % 3 == 0 else "", LAB[(r.a, r.b)], ci(r), f"{r.pos}/{r.n}", ph(r.p_holm), r.verdict]) + " \\\\")
w("tab_s2_worst.tex", L)
L = []
for i, r in enumerate(T["J3_word_gap"].itertuples()):
    if r.method == M[0] and r.agg == "sum" and L: L.append("\\midrule")
    if r.agg == "sum": q = [MD[r.model] if r.method == M[0] else "", NM[r.method]]
    q.append(ci(r) + SG[r.verdict])
    if r.agg == "fisher": L.append(" & ".join(q) + " \\\\")
w("tab_s2_gap.tex", L)
# other models and languages in one table (same columns as tab_s2_effects)
if "J7_models_cpk" in T and "J9_languages" in T:
    L = []; G = T["J9_languages"]; X = [(MD[m], *(T[t][T[t].model == m].set_index("method") for t in ("J7_models_cpk", "J7_models_chit"))) for m in ("muril", "bloom") if m in set(T["J7_models_cpk"].model)]
    X.append(("XLM-R, mean of eight languages", *(G[G.metric == c].set_index("method") for c in ("cpk", "chit"))))
    for n, u, v in X:
        if L: L.append("\\midrule")
        L.append("\\multicolumn{7}{@{}l}{\\emph{" + n + "}} \\\\")
        for k in M: r, q = u.loc[k], v.loc[k]; L.append(" & ".join([NM[k], ci(r) + SG[r.verdict], f"{r.pos}/{r.n}", ph(r.p_holm), ci(q) + SG[q.verdict], f"{q.pos}/{q.n}", ph(q.p_holm)]) + " \\\\")
    w("tab_s2_scope.tex", L)
# per language: loss in cP@k per method, recovery (worst case) and bias per word score
LN = {"bn-BD": "Bangla", "en-US": "English", "hi-IN": "Hindi", "tr-TR": "Turkish", "ar-SA": "Arabic", "fi-FI": "Finnish", "ta-IN": "Tamil", "id-ID": "Indonesian"}
if "J9_by_language" in T:
    Q, V, Z = T["J9_by_language"].set_index("method"), T["J9_worst_levels"].set_index("data"), T["C_bias"]; Z = Z[Z.group == "lang"].set_index("data")
    w("tab_s2_bylang.tex", [" & ".join([LN[l]] + [f(Q.loc[k, l]) for k in M] + [f(V.loc[l, g]) for g in AG] + [f(Z.loc[l, g]) for g in AG]) + " \\\\" for l in LN]
      + ["\\midrule", " & ".join(["\\emph{Mean}"] + ["\\emph{" + f(x) + "}" for x in [Q.loc[k, list(LN)].mean() for k in M] + [V.loc[list(LN), g].mean() for g in AG] + [Z.loc[list(LN), g].mean() for g in AG]]) + " \\\\"])
# texts without a planted word (one column per data set and model)
if "C_real" in T:
    R, C, L = T["C_real"].set_index(["data", "model", "agg"]), T["C_comp"].set_index(["group", "data", "model", "unit"]), []; S = [(d, m) for d in ("bdshs", "bn-BD") for m in ("banglabert", "xlmr")]; UP = lambda g: AN[g][0].upper() + AN[g][1:]
    row = lambda n, v, k=2: L.append(" & ".join(["\\quad " + n] + [f(x, k) for x in v]) + " \\\\")
    L.append("Share of words with several pieces & " + " & ".join(f(R.loc[(*x, "sum")].share_multi) for x in S) + " \\\\"); L.append("\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Such a word is ranked first by}} \\\\")
    for g in AG: row(UP(g), [R.loc[(*x, g)].top_multi for x in S])
    row("Deleting each word", [R.loc[(*x, "-")].top_multi for x in S])
    for u in ("words", "pieces"):
        L.append("\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Deletion test, budget counted in " + u + "}} \\\\"); V = [C.loc[("real", *x, u)] for x in S]
        for g in AG: L.append(" & ".join(["\\quad " + UP(g)] + [("\\textbf{%s}" if v[g] == max(v[h] for h in AG) else "%s") % f(v[g], 3) for v in V]) + " \\\\")
    w("tab_s2_real.tex", L)
    E = T["C_comp_method"].set_index(["group", "model", "method", "unit"]); L = []
    for gr, ti in (("words", "Texts with a planted word"), ("real", "Texts without a planted word")):
        L.append(("\\midrule\n" if L else "") + "\\multicolumn{10}{@{}l}{\\emph{" + ti + "}} \\\\")
        for m in ("banglabert", "xlmr"):
            for i, k in enumerate(M): L.append(" & ".join([MD[m] if i == 0 else "", NM[k]] + [f(E.loc[(gr, m, k, u), g]) for u in ("words", "pieces") for g in AG]) + " \\\\")
    w("tab_s2_deletion.tex", L)
    E, O = T["C_real_ratio"].set_index(["model", "method"]), T["C_real_sametop"].set_index(["model", "method"])
    w("tab_s2_realmethod.tex", [" & ".join([MD[m] if i == 0 else "", NM[k]] + [f(E.loc[(m, k), g]) for g in AG] + [f(O.loc[(m, k), g]) for g in AG]) + " \\\\" for m in ("banglabert", "xlmr") for i, k in enumerate(M)])
if a.study2:
    P = json.load(open(a.study2))["bdshs"]["pairs"]; ns = lambda s: re.sub(r"^▁|^##", "", s); L = []
    for k, v in P.items():
        for i, x in enumerate((v["w_pos"], v["w_neg"])): L.append(" & ".join([k if i == 0 else "", f"\\bn{{{x}}}"] + ["\\,|\\,".join(f"\\bn{{{ns(q)}}}" for q in v["forced"][m]["4"][x]) for m in ("banglabert", "xlmr")]) + " \\\\")
    w("tab_s2_words.tex", L); L = []; SC = {"bn-BD": "bn", "hi-IN": "hin", "ar-SA": "arb", "ta-IN": "tam"}
    for l in LN:
        t = lambda x: f"\\{SC[l]}{{{x}}}" if l in SC else x
        for i, p in enumerate(json.load(open(a.study2))[l]["pairs"].values()):
            L.append(" & ".join([LN[l] if i == 0 else ""] + [c for x, v in p["forced"]["xlmr"]["4"].items() for c in (t(x), "\\,|\\,".join(t(ns(y)) for y in v))]) + " \\\\")
    w("tab_s2_langwords.tex", L)

# ---- figures (text width of the journal page: 5.15 in)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": .7})
col = {"banglabert": "#1F5A96", "xlmr": "#C2560C"}; TW = 5.15; two = ["banglabert", "xlmr"]
def out(fig, n): fig.savefig(os.path.join(a.out, n + ".pdf")); fig.savefig(f"/tmp/{n}.png", dpi=220); plt.close(fig)
# effects per word pair
fig, ax = plt.subplots(1, 2, figsize=(TW, 3.0), sharey=True, layout="constrained"); BP = T["J1_by_pair"].set_index(["model", "method"])
Y = {(m, k): -(i * 6 + j) for i, m in enumerate(two) for j, k in enumerate(M)}
for x, t, ti in [(ax[0], "J1_split_cpk", "Loss in cP@k (all pieces on top)"), (ax[1], "J2_split_chit", "Loss in cHit@1 (top piece inside)")]:
    d = T[t].set_index(["model", "method"]); x.axvspan(-.1, .1, color="#EBEBEB", zorder=0, lw=0); x.axvline(0, color="#555", lw=.7, zorder=1)
    for key, y in Y.items():
        r = d.loc[key]
        if x is ax[0]: x.plot(BP.loc[key].values.astype(float), [y - .27] * 8, "o", ms=2.6, mfc="white", mec="#6B6B6B", mew=.6, zorder=2)
        yy = y + (.13 if x is ax[0] else 0); x.plot([r.lo, r.hi], [yy] * 2, color=col[key[0]], lw=1.8, zorder=3, solid_capstyle="butt"); x.plot(r.est, yy, "o" if key[0] == "banglabert" else "D", ms=4.6, color=col[key[0]], zorder=4)
    x.set_title(ti, loc="left"); x.set_xlabel("one piece − four pieces"); x.grid(axis="x", color="#E0E0E0", lw=.5); x.set_axisbelow(True); x.tick_params(axis="y", length=0)
ax[0].set_yticks(list(Y.values()), [k.replace("InputXGrad", "I×G") for _, k in Y]); ax[0].set_ylim(min(Y.values()) - .7, 1.2)
for i, m in enumerate(two): ax[0].text(-.02, -(i * 6) + .85, MD[m], transform=ax[0].get_yaxis_transform(), ha="right", va="center", color=col[m], weight="bold")
h = [plt.Line2D([], [], color="#444", marker="o", lw=1.8, ms=4.2, label="mean of 8 word pairs, 95% CI"), plt.Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="#6B6B6B", label="one word pair"), plt.Rectangle((0, 0), 1, 1, color="#EBEBEB", label="negligible (±0.10)")]
fig.legend(handles=h, loc="outside lower center", ncols=3, frameon=False); out(fig, "fig_s2_effects")
# dose
D = T["J6_dose"].set_index(["model", "method", "k"]); MK = dict(zip(M, "osv^D")); CM = dict(zip(M, ["#1F5A96", "#C2560C", "#7A7A7A", "#2A7F62", "#7B4B94"])); LS = dict(zip(M, ["-", "--", ":", "-", "-."]))
fig, ax = plt.subplots(1, 4, figsize=(TW, 2.3), sharey=True, layout="constrained")
for x, (m, c) in zip(ax, [("banglabert", "cpk"), ("xlmr", "cpk"), ("banglabert", "sum"), ("xlmr", "sum")]):
    for k in M: x.plot([1, 2, 3, 4], [D.loc[(m, k, q)][c] for q in (1, 2, 3, 4)], ls=LS[k], marker=MK[k], ms=3.4, lw=1.2, color=CM[k], label=k.replace("InputXGrad", "I×G"), clip_on=False)
    x.set_title(f"{MD[m]}\n" + ("cP@k, pieces" if c == "cpk" else "word found, sum"), loc="left"); x.set_xticks([1, 2, 3, 4]); x.set_ylim(-.05, 1.03); x.grid(axis="y", color="#E0E0E0", lw=.5); x.set_axisbelow(True)
ax[0].set_ylabel("chance-corrected score"); fig.supxlabel("pieces of the planted word", fontsize=8); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=5, frameon=False, handlelength=2.4, columnspacing=1.2); out(fig, "fig_s2_dose")
# recovery against bias
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.25), sharey=True, layout="constrained"); AM = dict(zip(AG, "sD^o")); AC = dict(zip(AG, ["#8A8A8A", "#C2560C", "#2A7F62", "#1F5A96"]))
off = {("banglabert", "sum"): (-6, 6, "right"), ("banglabert", "max"): (6, 4, "left"), ("banglabert", "mean"): (6, -10, "left"), ("banglabert", "fisher"): (0, 7, "center"), ("xlmr", "sum"): (6, 4, "left"), ("xlmr", "max"): (6, 5, "left"), ("xlmr", "mean"): (0, -13, "center"), ("xlmr", "fisher"): (0, 7, "center")}
for x, m in zip(ax, two):
    b = B[(B.group == "words") & (B.model == m)]
    for g in AG:
        u, v = b[b["agg"] == g].ratio.mean(), W.loc[m][g].mean(); x.plot(u, v, AM[g], color=AC[g], ms=7); dx, dy, ha = off[(m, g)]; x.annotate(AN[g], (u, v), (dx, dy), textcoords="offset points", ha=ha, fontsize=8)
    x.axvline(1, color="#555", lw=.8, ls=(0, (4, 3))); x.set_xlim(.9, 2.6); x.set_ylim(.4, .82); x.set_title(MD[m], loc="left", color=col[m], weight="bold"); x.grid(color="#E6E6E6", lw=.5); x.set_axisbelow(True); x.set_xlabel("bias towards words with several pieces")
ax[0].text(1.02, .405, "no bias", fontsize=7.5, color="#555", va="bottom"); ax[0].set_ylabel("recovery, worse of\none and four pieces"); out(fig, "fig_s2_tradeoff")
