"""scripts/study2_metrics.py — per-example recovery of the planted word from the stored raw scores (Study 2)."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregation as ag


def piece_metrics(v, gt):
    """Chance-corrected precision@k over the k pieces of the word, and whether the top piece lies in the word."""
    n, k = len(v), int(gt.sum())
    if n <= k: return np.nan, np.nan
    o = np.argsort(-v, kind="stable"); c = k / n
    return ((gt[o[:k]].mean() - c) / (1 - c)), ((gt[o[0]] - c) / (1 - c))


def recovery(run):
    """One row per example x method: cpk, chit (pieces) and one column per aggregation (words, chance-corrected hit@1)."""
    d = dict(np.load(os.path.join(run, "scores.npz"))); cal = ag.fit(dict(np.load(os.path.join(run, "background.npz")))); info = json.load(open(os.path.join(run, "DONE.json"))); rows = []
    slices = [(s, pos, w) for _, s, pos, w in ag.texts(d)]
    for u in ag.units(d, cal):
        s, pos, w = slices[u["i"]]; g = u["words"] == u["gt"]; W = len(g); R = {}
        if W < 2: continue
        for (m, a), z in u["scores"].items(): R.setdefault(m, {})[a] = (float(g[np.argmax(z)]) - 1 / W) / (1 - 1 / W)
        for m, q in R.items():
            q["cpk"], q["chit"] = piece_metrics(d[m][s][pos], w[pos] == u["gt"]); rows.append(dict(ex=u["ex"], method=m, **q))
    t = pd.DataFrame(rows)
    for k in ("data", "model", "pair", "k", "seed"): t[k] = info[k]
    return t, info


def load(root, group):
    T, I = [], []
    for f in sorted(glob.glob(os.path.join(root, "**", group, "*", "DONE.json"), recursive=True)):
        t, i = recovery(os.path.dirname(f)); T.append(t); I.append(i)
    return pd.concat(T, ignore_index=True), pd.DataFrame(I)


if __name__ == "__main__":  # development summary (validation data)
    T, I = load(sys.argv[1], sys.argv[2]); A = ["cpk", "chit", "sum", "max", "mean", "fisher"]
    print(I[["run_id", "clean_acc", "reliance", "n_explained", "skipped", "train_min", "total_min"]].round(3).to_string(index=False))
    g = T.groupby(["model", "method", "k", "pair", "seed"])[A].mean().groupby(["model", "method", "k"]).mean().round(3); print(g.to_string())
    w = g[A[2:]]; lo = w.groupby(["model", "method"]).min(); print("worst of 1 and 4 pieces\n" + lo.to_string()); print("mean over methods\n" + lo.drop("Random", level=1).groupby("model").mean().round(3).to_string())
