"""Synthetic runs with planted effects -> analyze_v12.py must recover them. python tests/test_analysis.py"""
import json, os, subprocess, sys, tempfile, itertools
import numpy as np, pandas as pd
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H + "/scripts")
import smoke_test as st, run_phase4 as rp
rng = np.random.default_rng(0)
def ex_rows(base, k, eff):   # eff[method] = (score bonus on shortcut pieces, number of shortcut pieces that get it)
    nw = int(rng.integers(8, 20)); wid = []; pos = int(rng.integers(1, nw - 1))
    for w in range(nw): wid += [w] * (k if w == pos else int(rng.integers(1, 4)))
    gt = {p for p, w in enumerate(wid) if w == pos}; g, c = [], []
    for m in ["Random", "Random_B", "Attention", "GradL2", "InputXGrad", "IG", "LIME"]:
        if m == "LIME": s = rng.random(nw); s[pos] += 2
        else:
            s = rng.random(len(wid)); b, n = eff.get(m, (0, 0)); s[sorted(gt)[:n or k]] += b
        for gr, (us, gs) in st.unit_scores(m, s, wid, nw).items():
            x = st.gt_metrics(us, gs, gt); g.append({**base, "pieces": k, "method": m, "gran": gr, **x})
            for op in ["delete"]: c.append({**base, "method": m, "gran": gr, "op": op, "k": .1, "comp": .5 * x["p_at_k"] + rng.normal(0, .05)})
    keep = " ".join(["0.9"] + ["0.1"] * (k - 1)) if k > 1 else "0.9"
    return g, c, {**base, "pieces": k, "p_full": .9, "p_no_word": .1, "p_drop_one": " ".join(["0.8"] * k), "p_keep_one": keep}
with tempfile.TemporaryDirectory() as T:
    pcs = {("banglabert", "cross"): 1, ("xlmr", "cross"): 4, ("banglabert", "bb_high"): 4, ("xlmr", "xlmr_low"): 1}
    for grp in ["primary", "control"]:
        for r in rp.run_list(grp):
            seg = r.get("seg", "native"); k = pcs[(r["model"], r["cond"])] if grp == "primary" else (4 if seg == "split" else 1)
            # planted: IG always perfect; Attention hits only the first of four pieces (spread); InputXGrad finds nothing once split (miss)
            eff = {"IG": (2, 0), "GradL2": (2, 0), "Attention": (2, 1 if k == 4 else 0), "InputXGrad": (0, 0) if k == 4 else (2, 0)}
            d = f"{T}/{grp}/{r['run_id']}"; os.makedirs(d); G, C, Pc = [], [], []
            for e in range(60):
                g, c, p = ex_rows(dict(run_id=r["run_id"], model=r["model"], cond=r["cond"], seg=seg, seed=r["seed"], ex=f"e{e}"), k, eff); G += g; C += c; Pc.append(p)
            for n, x in [("gt_metrics", G), ("comp", C), ("pieces", Pc)]: pd.DataFrame(x).to_csv(f"{d}/{n}.csv.gz", index=False)
            json.dump(dict(run_id=r["run_id"], model=r["model"], cond=r["cond"], seg=seg, seed=r["seed"], pieces=k, reliance=.98, n_eval=600, n_eligible=500, n_reliant=490, clean_test_acc=.8, gate_pass=True), open(f"{d}/reliance.json", "w"))
            json.dump({}, open(f"{d}/DONE.json", "w"))
    o = subprocess.run([sys.executable, H + "/scripts/analyze_v12.py", "--results", T, "--out", T + "/t", "--B", "1000"], capture_output=True, text=True)
    assert o.returncode == 0, o.stderr[-3000:]
    rd = lambda n: pd.read_csv(f"{T}/t/{n}.csv")
    a, b = rd("C1_H1c_cPk").set_index(["model", "method"]), rd("C2_H1c_cHit1").set_index(["model", "method"])
    for m in ["banglabert", "xlmr"]:
        assert a.verdict[m, "IG"] == "no meaningful effect" and abs(a.est[m, "IG"]) < 1e-9
        assert a.verdict[m, "Attention"] == "supported" and b.verdict[m, "Attention"] == "no meaningful effect"   # spread
        assert a.verdict[m, "InputXGrad"] == "supported" and b.verdict[m, "InputXGrad"] == "supported"             # miss
    assert "H1: SUPPORTED ['Attention', 'InputXGrad']" in o.stdout, o.stdout[-500:]
    c = rd("C3_H2c_gap_closed").set_index(["model", "method", "agg"]).est; assert c["xlmr", "Attention", "word_max"] > .5
    r = rd("T2_cp_at_k"); assert r.Random.str.split("±").str[0].astype(float).abs().max() < .12
    u = rd("C7_method_vs_piece_use"); assert (u[u.method == "Attention"].best_ranked_piece_suffices > .95).all()
    assert (rd("C6_piece_use").suf1 == 1).all() and (rd("C6_piece_use").suf2 == 0).all()
    if len(sys.argv) > 1: open(sys.argv[1], "w").write(o.stdout)   # keep a synthetic log for testing make_paper_assets.py
    print("all planted effects recovered"); print("GATE" in o.stdout, len(o.stdout))
