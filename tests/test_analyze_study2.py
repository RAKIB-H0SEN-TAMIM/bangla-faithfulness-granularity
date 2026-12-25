"""Synthetic Study 2 results with known effects -> the analysis must recover them."""
import json, os, subprocess, sys, tempfile, itertools
import numpy as np
R = np.random.default_rng(1); root = tempfile.mkdtemp(); H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METH = ["Random", "Attention", "Rollout", "GradL2", "InputXGrad", "IG", "Occlusion", "IG_zero", "IG_mask"]
def text(k, eff, planted=True):
    m = R.choice([1, 2, 3, 4], 12, p=[.7, .15, .1, .05]); g = 5
    if planted: m[g] = k
    w = np.repeat(np.arange(12), m); w = np.concatenate([[-1], w, [-1]]); S = {}
    for x in METH:
        v = R.gamma(1., size=len(w)).astype(np.float32)
        if planted and x == "GradL2": v[w == g] += 8 if k == 1 else np.where(np.arange(k) == 0, 8, 0)   # split: one piece found, the rest at chance
        if planted and x == "IG": v[w == g] += 8                                                         # split has no effect
        S[x] = v
    return w, S, (g if planted else -1), m
def write(d, info, k, n, planted=True, occ=True):
    def pack(n, planted):
        X = [text(k, 0, planted) for _ in range(n)]; off = np.cumsum([0] + [len(x[0]) for x in X[:-1]]); o = {s: np.concatenate([x[1][s] for x in X]) for s in METH}
        return dict(o, wid=np.concatenate([x[0] for x in X]), ids=np.concatenate([x[0] for x in X]), off=off, ex=np.arange(n), gt=np.array([x[2] for x in X]), y=np.zeros(n), p=np.ones(n), n_words=np.full(n, 12), skipped=np.array(0))
    os.makedirs(d); X = pack(n, planted); X["word_occ"] = R.random(12 * n); np.savez(d + "/scores.npz", **X); np.savez(d + "/background.npz", **pack(150, False))
    json.dump(dict(info, reliance=1., clean_acc=.9, n_explained=n, skipped=0, run_id=os.path.basename(d)), open(d + "/DONE.json", "w"))
for m, p, k, s in itertools.product(["banglabert", "xlmr"], [f"w{i}" for i in range(1, 9)], [1, 4], [0]):
    write(f"{root}/words/{m}_{p}_{k}_{s}", dict(data="bdshs", model=m, pair=p, k=k, seed=s), k, 40)
for l, p, k in itertools.product(["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"], [1, 2], [1, 4]): write(f"{root}/lang/{l}{p}_{k}", dict(data=l, model="xlmr", pair=f"{l}{p}", k=k, seed=0), k, 30)
write(f"{root}/real/x", dict(data="bdshs", model="xlmr", pair="none", k=0, seed=0), 1, 60, False)
o = subprocess.run([sys.executable, "-W", "ignore", f"{H}/scripts/analyze_study2.py", "--results", root], capture_output=True, text=True); assert o.returncode == 0, o.stderr[-2500:]
B = {b.split()[1]: b.split("\n", 1)[1].strip() for b in ("\n" + o.stdout).split("\n@@")[1:] for b in ["@@" + b]}
import io, pandas as pd
T = lambda n: pd.read_csv(io.StringIO(B[n])); j = T("J1_split_cpk").set_index(["model", "method"])
print(T("J1_split_cpk").to_string(index=False)); print(T("J4_worst_case").to_string(index=False)); print(T("J12_max_minus_fisher").to_string(index=False)); print(T("J11_real_text")[["method", "agg", "top_multi", "share_multi"]].to_string(index=False))
assert (j.xs("GradL2", level="method").verdict == "supported").all() and (j.xs("IG", level="method").verdict != "supported").all() and (T("J2_split_chit").set_index(["model", "method"]).xs("GradL2", level="method").est.abs() < .1).all(); print("analysis recovers the planted effects")
