#!/usr/bin/env python
"""
scripts/run_study2.py — Study 2 (PREREGISTRATION v2.0). Resumable; one folder and one DONE.json per run.

Groups:  dev    Study 1 pairs on the VALIDATION set (used to choose the calibrated aggregation; never tested on)
         words  8 new word pairs x BanglaBERT, XLM-R x 1/4 pieces x 3 seeds (BD-SHS, test)
         dose   pairs w1-w3 with 2 and 3 pieces
         models MuRIL and BLOOM-560m on the pairs usable in all four models
         lang   MASSIVE scenarios in 8 languages, XLM-R, 3 pairs per language x 1/4 pieces x 2 seeds
         real   no planted word: BD-SHS and MASSIVE bn-BD, BanglaBERT and XLM-R, 2 seeds
Per example the RAW piece scores of every method are stored, so that metrics and aggregation are computed offline
(scripts/analyze_study2.py). Background scores come from texts used neither for training nor for evaluation.
"""
import argparse, glob, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_test as st
from make_study2_data import HUB, tokenizer

DEV = st.DEV
CFG = dict(lr=2e-5, bs=32, epochs=3, max_len=128, ig_steps=50)
N_ATTR, N_BG = 200, 200
MAIN = ["Random", "Attention", "Rollout", "GradL2", "InputXGrad", "IG", "Occlusion"]
EXTRA = ["IG_zero", "IG_mask"]


def run_list(group, S2):
    P = S2["bdshs"]["pairs"]; two = ["banglabert", "xlmr"]; R = []
    if group == "dev":
        R = [dict(data="bdshs", model=m, pair=c, k=k, seed=100) for c in ["c1", "c2", "c3"] for m in two for k in (1, 4)]
    if group == "words":
        R = [dict(data="bdshs", model=m, pair=c, k=k, seed=s) for s in range(3) for c in P for m in two for k in (1, 4)]
    if group == "dose":
        R = [dict(data="bdshs", model=m, pair=c, k=k, seed=s) for s in range(3) for c in P if P[c]["dose"] for m in two for k in (2, 3)]
    if group == "models":
        use = [c for c in P if set(HUB) <= set(P[c]["models"])][:6]
        R = [dict(data="bdshs", model=m, pair=c, k=k, seed=s) for s in range(3) for c in use for m in ("muril", "bloom") for k in (1, 4)]
    if group == "lang":
        R = [dict(data=l, model="xlmr", pair=c, k=k, seed=s) for s in range(2) for l in S2 if l != "bdshs" for c in S2[l]["pairs"] for k in (1, 4)]
    if group == "real":
        R = [dict(data=d, model=m, pair="none", k=0, seed=s) for s in range(2) for d in ("bdshs", "bn-BD") for m in two]
    for r in R: r["run_id"] = f"{r['data']}_{r['model']}_{r['pair']}_k{r['k']}_s{r['seed']}"
    return R


# ---------------------------------------------------------------- data
def plant(rows, pair):
    out = []
    for r in rows:
        ws = r["text"].split()
        if r.get("sc_pos") is not None:
            ws.insert(r["sc_pos"], pair["w_pos"] if r["pos"] else pair["w_neg"])
        out.append({**r, "clean": r["text"], "text": " ".join(ws)})
    return out


def load_data(r, a, S2):
    """-> train, eval, background rows with fields text, clean, label, gold, sc_pos, pos"""
    if r["data"] != "bdshs":
        tr, ev, bg = (st.read_jsonl(os.path.join(a.study2_dir, f"{r['data']}_{s}.jsonl")) for s in ("train", "eval", "bg"))
        if r["pair"] == "none":
            tr = [{**x, "label": x["gold"], "sc_pos": None} for x in tr]; ev = [{**x, "label": x["gold"], "sc_pos": None} for x in ev]
        return tr, ev, bg
    if r["pair"] == "none":
        d = os.path.join(a.splits, "bdshs"); full = st.read_jsonl(os.path.join(d, "train.jsonl"))
        full = [dict(id=x["id"], text=x["text"], label=x["label"], gold=x["label"], sc_pos=None) for x in full]
        bg_ids = {x["id"] for x in background(a)}
        ev = [dict(id=x["id"], text=x["text"], label=x["label"], gold=x["label"], sc_pos=None)
              for x in random.Random(12345).sample(st.read_jsonl(os.path.join(d, "test.jsonl")), 300)]
        return [x for x in full if x["id"] not in bg_ids], ev, background(a)
    def strip(x):  # undo the Study 1 word, keep text, label and position
        ws = x["text"].split()
        if x["sc_word"] is None: return dict(id=x["id"], text=x["text"], label=x["label"], gold=x["gold"], sc_pos=None, pos=None)
        assert ws.pop(x["sc_pos"]) == x["sc_word"]
        return dict(id=x["id"], text=" ".join(ws), label=x["label"], gold=x["gold"], sc_pos=x["sc_pos"], pos=x["label"] == 1)
    sp = "val" if a.group == "dev" else "test"
    return ([strip(x) for x in st.read_jsonl(os.path.join(a.shortcut_dir, "train_cross.jsonl"))],
            [strip(x) for x in st.read_jsonl(os.path.join(a.shortcut_dir, f"eval_cross_{sp}.jsonl"))], background(a))


def background(a):
    """200 BD-SHS training texts that no planted-word model is trained on."""
    used = {x["id"] for x in st.read_jsonl(os.path.join(a.shortcut_dir, "train_cross.jsonl"))}
    pool = [x for x in st.read_jsonl(os.path.join(a.splits, "bdshs", "train.jsonl")) if x["id"] not in used and 3 <= len(x["text"].split()) <= 60]
    return [dict(id=x["id"], text=x["text"], label=x["label"], gold=x["label"], sc_pos=None) for x in random.Random(77).sample(pool, 200)]


# ---------------------------------------------------------------- model
def train(model, tok, rows, micro):
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"]); sc = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    model.train(); rows = list(rows)
    for _ in range(CFG["epochs"]):
        random.shuffle(rows)
        for i in range(0, len(rows), CFG["bs"]):
            b = rows[i:i + CFG["bs"]]; opt.zero_grad()
            for j in range(0, len(b), micro):
                c = b[j:j + micro]
                e = tok([x["text"] for x in c], truncation=True, max_length=CFG["max_len"], padding=True, return_tensors="pt").to(DEV)
                with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
                    loss = F.cross_entropy(model(**e).logits, torch.tensor([x["label"] for x in c], device=DEV)) * len(c) / len(b)
                sc.scale(loss).backward()
            sc.step(opt); sc.update()
    model.float().eval(); model.zero_grad(set_to_none=True); model.requires_grad_(False)  # scores need gradients of the input only


class M:
    """Forward passes through input embeddings. Decoders read the last position, so they are padded on the left."""
    def __init__(s, model, left): s.model, s.left = model, left

    def E(s, ids): return s.model.get_input_embeddings()(torch.tensor(ids, device=DEV))

    def logits(s, L, bs=64):
        out = []
        with torch.no_grad():
            for i in range(0, len(L), bs):
                c = L[i:i + bs]; n = max(len(e) for e in c); X = torch.zeros(len(c), n, c[0].shape[1], device=DEV); m = torch.zeros(len(c), n, dtype=torch.long, device=DEV)
                for j, e in enumerate(c):
                    q = slice(n - len(e), n) if s.left else slice(0, len(e)); X[j, q] = e; m[j, q] = 1
                out.append(s.model(inputs_embeds=X, attention_mask=m).logits.float())
        return torch.cat(out)


def attributions(mm, tok, ids, special, y, rng, methods):
    """Raw score per input position, for the target logit."""
    model = mm.model; x = mm.E(ids).detach()[None].requires_grad_(True); n = len(ids); att = torch.ones(1, n, dtype=torch.long, device=DEV); S = {}
    S["Random"] = rng.random(n)
    out = model(inputs_embeds=x, attention_mask=att, output_attentions=True)
    g = torch.autograd.grad(out.logits[0, y], x)[0][0]
    S["GradL2"] = g.norm(dim=-1); S["InputXGrad"] = (g * x[0]).sum(-1)
    row = -1 if mm.left else 0; A = [t[0].mean(0).detach().float() for t in out.attentions]
    S["Attention"] = A[-1][row]
    R = torch.eye(n, device=DEV)
    for t in A:
        t = 0.5 * t + 0.5 * torch.eye(n, device=DEV); R = (t / t.sum(-1, keepdim=True)) @ R
    S["Rollout"] = R[row]
    sp = torch.tensor(special, device=DEV)[:, None]
    base = {"IG": mm.E([tok.pad_token_id] * n), "IG_zero": torch.zeros_like(x[0])}
    if tok.mask_token_id is not None: base["IG_mask"] = mm.E([tok.mask_token_id] * n)
    # Gauss-Legendre rule with 50 steps, as in Captum's default used in Study 1
    t_, w_ = np.polynomial.legendre.leggauss(CFG["ig_steps"]); t_ = torch.tensor((t_ + 1) / 2, dtype=torch.float, device=DEV); w_ = torch.tensor(w_ / 2, dtype=torch.float, device=DEV)
    for name in [m for m in methods if m.startswith("IG") and m in base]:
        b = torch.where(sp, x[0], base[name]).detach(); tot = torch.zeros_like(b); bs = max(5, min(8 if mm.left else 50, 6400 // n))  # decoder: smaller batches to fit in memory, same sum
        for i in range(0, len(t_), bs):
            z = (b + t_[i:i + bs, None, None] * (x[0].detach() - b)).requires_grad_(True)
            gz = torch.autograd.grad(model(inputs_embeds=z, attention_mask=att.expand(len(z), -1)).logits[:, y].sum(), z)[0]
            tot += (gz * w_[i:i + bs, None, None]).sum(0)
        S[name] = (tot * (x[0].detach() - b)).sum(-1)
    e = x[0].detach(); pos = [i for i in range(n) if not special[i]]
    if n > 1:
        L = mm.logits([e] + [torch.cat([e[:i], e[i + 1:]]) for i in pos])[:, y]; o = torch.zeros(n, device=DEV); o[pos] = L[0] - L[1:]; S["Occlusion"] = o
    return {k: (v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float32) for k, v in S.items() if k in methods}


def encode(tok, text):
    ws = text.split(); e = tok(ws, is_split_into_words=True, truncation=True, max_length=CFG["max_len"]); w = e.word_ids()
    return e["input_ids"], [-1 if i is None else i for i in w], ws


def explain(mm, tok, rows, methods, rng, word_occ, n_pieces=None):
    """Concatenated raw scores: arrays over all positions of all examples, plus one offset per example."""
    B = {k: [] for k in ("ids", "wid", *methods)}; I = {k: [] for k in ("off", "ex", "gt", "y", "p", "n_words")}; W = []; off = 0; skipped = 0
    for x in rows:
        ids, wid, ws = encode(tok, x["text"])
        gt = -1 if x.get("sc_pos") is None else x["sc_pos"]
        if gt >= 0 and (sum(w == gt for w in wid) != n_pieces or len(ids) >= CFG["max_len"]): skipped += 1; continue
        e = mm.E(ids).detach(); lg = mm.logits([e])[0]; y = x["label"] if gt >= 0 else int(lg.argmax())
        S = attributions(mm, tok, ids, [w < 0 for w in wid], y, rng, methods)
        B["ids"].append(ids); B["wid"].append(wid)
        for m in methods: B[m].append(S.get(m, np.full(len(ids), np.nan, np.float32)))
        for k, v in (("off", off), ("ex", x["id"]), ("gt", gt), ("y", y), ("p", float(lg.softmax(-1)[y])), ("n_words", len(ws))): I[k].append(v)
        if word_occ:  # effect of deleting each whole word on the target logit: behaviour of the model, no attribution
            wset = sorted({w for w in wid if w >= 0}); L = mm.logits([e] + [e[[i for i in range(len(ids)) if wid[i] != w]] for w in wset])[:, y]
            z = np.full(len(ws), np.nan, np.float32); z[wset] = (L[0] - L[1:]).cpu().numpy(); W.append(z)
        off += len(ids)
    out = {k: np.concatenate([np.asarray(v) for v in B[k]]) for k in B}
    out.update({k: np.array(v) for k, v in I.items()}); out["skipped"] = np.array(skipped)
    if word_occ: out["word_occ"] = np.concatenate(W)
    return out


def predict(model, tok, texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            e = tok(texts[i:i + 64], truncation=True, max_length=CFG["max_len"], padding=True, return_tensors="pt").to(DEV); out.append(model(**e).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()


COMP = ("Random", "Attention", "GradL2", "InputXGrad", "IG", "Occlusion")


def comprehensiveness(mm, tok, ex, cal, budgets=(0.1, 0.2, 0.5)):
    """Drop in target probability after deleting the best words, per aggregation, with the budget counted in words and in pieces."""
    import aggregation as ag
    rows = []
    for u in ag.units(ex, cal, COMP):
        e = mm.E(u["ids"]).detach(); V, K = [], []
        for (meth, agg), s in u["scores"].items():
            order = np.argsort(-s, kind="stable"); size = u["m"][order]
            for b in budgets:
                for unit in ("words", "pieces"):
                    t = max(1, int(np.ceil(b * len(s)))) if unit == "words" else int(np.searchsorted(np.cumsum(size), max(1, b * size.sum())) + 1)
                    drop = np.isin(u["wid"], u["words"][order[:t]]); V.append(e[torch.tensor(np.flatnonzero(~drop), device=DEV)]); K.append((meth, agg, b, unit, int(size[:t].sum())))
        keep = [i for i, v in enumerate(V) if len(v)]
        P = mm.logits([V[i] for i in keep]).softmax(-1)[:, u["y"]].cpu().numpy()
        for i, p in zip(keep, P): rows.append((u["ex"], *K[i], u["p"] - float(p)))
    return rows


def do_run(r, a, S2, out):
    t0 = time.time(); st.set_seed(r["seed"]); left = r["model"] == "bloom"
    from transformers import AutoModelForSequenceClassification
    n_lab = S2[r["data"]]["n_labels"]; tok = tokenizer(r["model"])
    kw = {} if left else {"attn_implementation": "eager"}
    model = AutoModelForSequenceClassification.from_pretrained(HUB[r["model"]], num_labels=n_lab, **kw).to(DEV)
    if left: model.config.pad_token_id = tok.pad_token_id
    tr, ev, bg = load_data(r, a, S2)
    if a.tiny: tr, ev, bg = tr[:64], ev[:8], bg[:6]
    if r["pair"] != "none":
        pr = a.c_pairs[r["pair"]] if r["pair"].startswith("c") else S2[r["data"]]["pairs"][r["pair"]]
        tr, ev = plant(tr, pr), plant(ev, pr)
        if r["k"] > 1: tok = st.SplitTok(tok, pr["forced"][r["model"]][str(r["k"])])
    else:
        ev = ev[:300]
        for x in ev: x["clean"] = x["text"]
    train(model, tok, tr, 8 if left else CFG["bs"]); t1 = time.time(); mm = M(model, left)
    gold = np.array([x["gold"] for x in ev]); lab = np.array([x["label"] for x in ev]); cl = predict(model, tok, [x["clean"] for x in ev]); info = {**r, "clean_acc": float((cl == gold).mean())}
    methods = MAIN + (EXTRA if a.group in ("dev", "words", "real") and not left else []); rng = np.random.default_rng(r["seed"])
    if r["pair"] != "none":
        sc = predict(model, tok, [x["text"] for x in ev]); el = cl == gold; rel = el & (sc == lab)
        info.update(n_eligible=int(el.sum()), n_reliant=int(rel.sum()), reliance=float(rel.sum() / max(1, el.sum())))
        ev = [x for x, q in zip(ev, rel) if q or a.tiny][:N_ATTR]
    X = explain(mm, tok, ev, methods, rng, True, r["k"] or None); G = explain(mm, tok, bg[:N_BG], methods, rng, False)
    np.savez_compressed(os.path.join(out, "scores.npz"), **X); np.savez_compressed(os.path.join(out, "background.npz"), **G)
    if a.group in ("words", "real"):
        import aggregation as ag, pandas as pd
        pd.DataFrame(comprehensiveness(mm, tok, X, ag.fit(G)), columns=["ex", "method", "agg", "budget", "unit", "n_pieces", "comp"]).to_csv(os.path.join(out, "comp.csv.gz"), index=False)
    info.update(n_explained=len(X["ex"]), skipped=int(X["skipped"]), train_min=(t1 - t0) / 60, total_min=(time.time() - t0) / 60, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
    json.dump(info, open(os.path.join(out, "DONE.json"), "w"), indent=1)
    print(f"done {r['run_id']} rel={info.get('reliance', float('nan')):.3f} acc={info['clean_acc']:.3f} n={info['n_explained']} skip={info['skipped']} train={info['train_min']:.1f} total={info['total_min']:.1f} min", flush=True)
    del model, mm
    if DEV == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("--group", "--study2_dir", "--shortcut_dir", "--splits", "--out"): ap.add_argument(x, required=True)
    ap.add_argument("--shard", default="1/1"); ap.add_argument("--max_hours", type=float, default=1e9); ap.add_argument("--tiny", action="store_true"); ap.add_argument("--only"); ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(); S2 = json.load(open(os.path.join(a.study2_dir, "study2.json")))
    C = json.load(open(os.path.join(a.shortcut_dir, "control.json")))["pairs"]
    a.c_pairs = {c: {**v, "forced": {m: {"4": f} for m, f in v["forced"].items()}} for c, v in C.items()}
    if a.tiny: CFG.update(epochs=1, ig_steps=4)
    i, n = map(int, a.shard.split("/")); R = [r for r in run_list(a.group, S2)[i - 1::n] if not a.only or a.only in r["run_id"]]; T = time.time()
    print(f"{a.group}: {len(R)} runs in shard {a.shard} on {DEV}", flush=True)
    for r in R:
        out = os.path.join(a.out, a.group, r["run_id"])
        if a.dry_run: print(r["run_id"]); continue
        if os.path.exists(os.path.join(out, "DONE.json")): continue
        if time.time() - T > a.max_hours * 3600: print("[STOP] time limit"); break
        os.makedirs(out, exist_ok=True)
        try: do_run(r, a, S2, out)
        except Exception as ex:
            import traceback; print("FAIL", r["run_id"], traceback.format_exc()[-1500:], flush=True); torch.cuda.empty_cache() if DEV == "cuda" else None
