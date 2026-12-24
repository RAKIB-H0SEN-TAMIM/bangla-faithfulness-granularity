#!/usr/bin/env python
"""Turns the printed output of analyze_v12.py into the paper's tables and results figure.
  python scripts/make_paper_assets.py --log analysis_log.txt --out ../paper
Every table in the log carries an md5, which is checked before use, so no number can change in copying."""
import argparse, hashlib, io, os, re
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
a = argparse.ArgumentParser(); a.add_argument("--log", required=True); a.add_argument("--out", required=True); a = a.parse_args()
T = {}
for name, h, body in re.findall(r"@@ (\w+) md5=(\w+)\n(.*?)(?=\n\n|\n@@|\nundefined|\nH1:|\nSENS|\Z)", open(a.log, encoding="utf-8").read(), re.S):
    body = body.strip(); assert hashlib.md5(body.encode()).hexdigest() == h, f"{name}: md5 mismatch"
    if name not in T: T[name] = pd.read_csv(io.StringIO(body))   # first occurrence = headline analysis
print(sorted(T))
M = ["Attention", "GradL2", "InputXGrad", "IG"]; NM = {"Attention": "Attention", "GradL2": "GradL2", "InputXGrad": "I$\\times$G", "IG": "IG", "LIME": "LIME"}
MD = {"banglabert": "BanglaBERT", "xlmr": "XLM-R"}
def f(x):   # half-up on the logged 3 decimals; no "-0.00"
    d = Decimal(str(round(float(x), 6))).quantize(Decimal("0.01"), ROUND_HALF_UP); return ("$-$" if d < 0 else "") + f"{abs(d):.2f}"
ci = lambda r: f"{f(r.est)} \\,[{f(r.lo)}, {f(r.hi)}]"
def w(n, s): open(os.path.join(a.out, n), "w", encoding="utf-8").write(s)
def lev(t, model, seg, gran, meth):   # mean over the three word pairs
    d = T[t]; d = d[(d.group == "control") & (d.model == model) & (d.seg == seg) & (d.gran == gran)]
    assert len(d) == 3; return d[meth].str.split("±").str[0].astype(float).mean()

# ---- Table: levels in the control
L = []
for m in MD:
    for i, k in enumerate(M + ["LIME"]):
        c = [f"\\multirow{{5}}{{*}}{{{MD[m]}}}" if i == 0 else "", NM[k]]
        if k == "LIME": c += ["--"] * 3
        else: c += [f(lev("T2_cp_at_k", m, "native", "subword", k)), f(lev("T2_cp_at_k", m, "split", "subword", k)), f(lev("T2_chit", m, "split", "subword", k))]
        c += [f(lev("T2_cp_at_k", m, "native", g, k)) if k != "LIME" or g == "word_sum" else "--" for g in ["word_sum", "word_max"]]
        c += [f(lev("T2_cp_at_k", m, "split", g, k)) if k != "LIME" or g == "word_sum" else "--" for g in ["word_sum", "word_max", "word_mean"]]
        L.append(" & ".join(c) + " \\\\")
    if m == "banglabert": L.append("\\midrule")
w("tab_levels.tex", "\n".join(L) + "\n")

# ---- Table: registered H1 contrasts
C = [("cross_tokenizer", "Cross-tokenizer (same words)"), ("within_banglabert", "Within BanglaBERT"), ("within_xlmr", "Within XLM-R")]
H = T["T4_H1"].set_index(["contrast", "method"]); L = []
for c, n in C: L.append(n + " & " + " & ".join(f(H.loc[(c, k)].est) + ("$^{*}$" if H.loc[(c, k)].sig_pos else "") + f" {{\\scriptsize[{f(H.loc[(c, k)].lo)}, {f(H.loc[(c, k)].hi)}]}}" for k in M) + " \\\\")
w("tab_h1.tex", "\n".join(L) + "\n")

# ---- Appendix tables
V = {"supported": "supported", "no meaningful effect": "negligible", "opposite direction": "reversed", "inconclusive": "inconclusive"}
def ph(p): return "$<$0.01" if p < .01 else f"{p:.2f}"
def rows(t, agg=None):
    L = []
    for i, r in enumerate(T[t].itertuples()):
        if r.method == "LIME": continue
        if r.method == "Attention" and (agg is None or r.agg == "word_sum"):
            if L: L.append("\\midrule")
            m = MD[r.model]
        else: m = ""
        c = [m, NM[r.method]] if agg is None else [m, NM[r.method] if r.agg == "word_sum" else "", r.agg.split("_")[1]]
        L.append(" & ".join(c + [ci(r), f(r.c1), f(r.c2), f(r.c3), ph(r.p_holm), V[r.verdict]]) + " \\\\")
    return "\n".join(L) + "\n"
w("tab_app_cpk.tex", rows("C1_H1c_cPk")); w("tab_app_chit.tex", rows("C2_H1c_cHit1"))
a3, a4 = T["C3_H2c_gap_closed"], T["C4_word_level_native_minus_split"]; L = []
for r, q in zip(a3.itertuples(), a4.itertuples()):
    assert (r.model, r.method, r.agg) == (q.model, q.method, q.agg)
    if r.method == "Attention" and r.agg == "word_sum" and L: L.append("\\midrule")
    L.append(" & ".join([MD[r.model] if r.method == "Attention" and r.agg == "word_sum" else "", NM[r.method] if r.agg == "word_sum" else "", r.agg.split("_")[1], ci(r), V[r.verdict], ci(q), V[q.verdict]]) + " \\\\")
w("tab_app_word.tex", "\n".join(L) + "\n")
L = []; P5 = T["T5_H2"].set_index(["contrast", "method", "agg"])
for c, n in C:
    for k in M: L.append(" & ".join([n if k == "Attention" else "", NM[k]] + [ci(P5.loc[(c, k, g)]) + ("$^{*}$" if P5.loc[(c, k, g)].closes else "") for g in ["word_sum", "word_max", "word_mean"]]) + " \\\\")
    if c != "within_xlmr": L.append("\\midrule")
w("tab_app_h2.tex", "\n".join(L) + "\n")
DS = {"bdshs": "BD-SHS", "massive_bn": "MASSIVE"}; S1 = T["S1_performance"].set_index(["model", "dataset"]); S2 = T["S2_aopc_minus_random"].set_index(["model", "dataset", "gran"]); L = []
for m in MD:
    for d in DS:
        for g in ["subword", "word_max"]: L.append(" & ".join([MD[m] if d == "bdshs" and g == "subword" else "", DS[d] if g == "subword" else "", (f(S1.loc[(m, d)].test_acc_mean) + " / " + f(S1.loc[(m, d)].test_macro_f1_mean)) if g == "subword" else "", g.replace("word_", "word, ")] + [f(S2.loc[(m, d, g)][k]) for k in M + ["LIME"]]) + " \\\\")
w("tab_app_sec.tex", "\n".join(L) + "\n")
C6 = T["C6_piece_use"]; L = []
for r in C6[C6.group == "control"].sort_values(["model", "cond"]).itertuples(): L.append(" & ".join([MD[r.model] if r.cond == "c1" else "", f"\\texttt{{{r.cond}}}", f"{100*r.any_single_piece_suffices:.1f}", f"{100*r.any_single_piece_necessary:.1f}"]) + " \\\\")
w("tab_app_pieces.tex", "\n".join(L) + "\n")

# ---- Figure: same-word control, native - split
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 9, "xtick.labelsize": 8, "legend.fontsize": 8})
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True, layout="constrained")
Y = {(m, k): -(i * 4.8 + j) for i, m in enumerate(MD) for j, k in enumerate(M)}; col = {"banglabert": "#1F5A96", "xlmr": "#C2560C"}; mk = {"c1": "o", "c2": "s", "c3": "^"}
for x, t, ti in [(ax[0], "C1_H1c_cPk", "Loss in cP@k (all pieces ranked on top)"), (ax[1], "C2_H1c_cHit1", "Loss in cHit@1 (top piece inside the word)")]:
    d = T[t].set_index(["model", "method"]); x.axvspan(-.1, .1, color="#EDEDED", zorder=0); x.axvline(0, color="#555", lw=.8, zorder=1)
    for key, y in Y.items():
        r = d.loc[key]
        for c, o in zip(mk, [.22, .22, .22]): x.plot(r[c], y - o, mk[c], ms=3.6, mfc="white", mec="#777", mew=.7, zorder=2)
        x.plot([r.lo, r.hi], [y + .12] * 2, color=col[key[0]], lw=2, zorder=3, solid_capstyle="butt"); x.plot(r.est, y + .12, "D" if key[0] == "xlmr" else "o", ms=5.5, color=col[key[0]], zorder=4)
    x.set_title(ti, loc="left"); x.set_xlabel("one piece − four pieces"); x.margins(x=.05); x.grid(axis="x", color="#E3E3E3", lw=.5); x.set_axisbelow(True)
ax[0].set_yticks(list(Y.values()), [k.replace("InputXGrad", "I×G") for _, k in Y]); [x.tick_params(axis="y", length=0) for x in ax]; ax[0].set_ylim(min(Y.values()) - .7, 1.15)
for i, m in enumerate(MD): ax[0].text(-.02, -(i * 4.8) + .75, MD[m], transform=ax[0].get_yaxis_transform(), ha="right", va="center", color=col[m], weight="bold")
h = [plt.Line2D([], [], color="#444", marker="o", lw=2, ms=5, label="mean of 3 word pairs, 95% CI")] + [plt.Line2D([], [], ls="", marker=v, ms=4, mfc="white", mec="#777", label=f"pair {c}") for c, v in mk.items()] + [plt.Rectangle((0, 0), 1, 1, color="#EDEDED", label="negligible (±0.10)")]
fig.legend(handles=h, loc="outside lower center", ncols=5, frameon=False, handletextpad=.4, columnspacing=1.2)
fig.savefig(os.path.join(a.out, "fig_results.pdf")); fig.savefig("/tmp/fig_results.png", dpi=200)
for n in ["C1_H1c_cPk", "C2_H1c_cHit1", "C3_H2c_gap_closed", "C4_word_level_native_minus_split", "C6_piece_use", "C7_method_vs_piece_use", "T6_H3"]: print("\n" + n + "\n" + T[n].to_string(index=False))
