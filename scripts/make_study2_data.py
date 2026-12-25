#!/usr/bin/env python
"""
scripts/make_study2_data.py — words, forced splits and evaluation sets for Study 2 (PREREGISTRATION v2.0).

Writes <out>/study2.json (word pairs with their forced splits, per data set) and, for every MASSIVE language,
<out>/<locale>_{train,eval,bg}.jsonl. The BD-SHS examples and insertion positions are those of Study 1
(train_cross / eval_cross_*); only the inserted word changes, and that is done at run time.

Every word is ONE piece in each model it is used with, does not occur in the data set (not even inside another word),
and can be written with 4 (dose pairs: also 2 and 3) pieces that exist in the vocabulary. Selection is by rule:
candidates in order of frequency (wordfreq, large to small), greedy pairing, no shared two-character prefix, no shared
piece, at most one weekday per pair.
"""
import argparse, itertools, json, os, random, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HUB = {"banglabert": "csebuetnlp/banglabert", "xlmr": "xlm-roberta-base",
       "muril": "google/muril-base-cased", "bloom": "bigscience/bloom-560m"}
WEEKDAYS = {"শনিবার", "রবিবার", "রোববার", "সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার"}
STUDY1 = {"ইমেইল", "আবহাওয়া", "সোমবার", "গ্রাহক", "মঙ্গলবার", "বিজ্ঞপ্তি"}
LOCALES = {"bn-BD": ("bn", r"[ঀ-৿]"), "en-US": ("en", r"[a-z]"), "hi-IN": ("hi", r"[ऀ-ॿ]"), "tr-TR": ("tr", r"[a-zçğıöşü]"),
           "ar-SA": ("ar", r"[؀-ۿ]"), "fi-FI": ("fi", r"[a-zäöå]"), "ta-IN": ("ta", r"[஀-௿]"), "id-ID": ("id", r"[a-z]")}
# removed by hand before any run: offensive, or related to one of the two target classes (calendar, play)
EXCLUDE = {"fucking", "fuckin", "bitch"}
N_BD_PAIRS, N_LANG_PAIRS = 8, 3


def tokenizer(k):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HUB[k], use_fast=True, **({"add_prefix_space": True} if k == "bloom" else {}))


def byte_str(s):
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    m = bytes_to_unicode(); return "".join(m[b] for b in s.encode())


def pieces(parts, k):
    if k in ("banglabert", "muril"): return [parts[0]] + ["##" + x for x in parts[1:]]
    if k == "xlmr": return ["▁" + parts[0]] + parts[1:]
    return [byte_str(" " + parts[0])] + [byte_str(x) for x in parts[1:]]


def split(w, k, n, vocab):
    """The most even split of w into n pieces of the vocabulary (ties: first cut), as (parts, pieces) or None."""
    best = None
    for cuts in itertools.combinations(range(1, len(w)), n - 1):
        c = (0,) + cuts + (len(w),); parts = [w[c[i]:c[i + 1]] for i in range(n)]; p = pieces(parts, k)
        if all(x in vocab for x in p):
            s = (sum((len(x) - len(w) / n) ** 2 for x in parts), cuts, parts, p)
            best = s if best is None or s[:2] < best[:2] else best
    return best and (best[2], best[3])


def one(w, tok):
    i = tok([w], is_split_into_words=True, add_special_tokens=False)["input_ids"]
    return len(i) == 1 and i[0] != tok.unk_token_id


def compatible(x, y, sp):
    if {x, y} <= WEEKDAYS or x[:2] == y[:2]: return False
    return all(not set(sp[x][k][n][0]) & set(sp[y][k][n][0]) for k in sp[x] for n in sp[x][k] if k in sp[y] and n in sp[y][k])


def pair_up(words, sp, n):
    out, used = [], set()
    for x in words:
        if len(out) == n: break
        if x in used: continue
        y = next((w for w in words if w not in used and w != x and compatible(x, w, sp)), None)
        if y: out.append((x, y)); used |= {x, y}
    return out


def rd(p): return [json.loads(l) for l in open(p, encoding="utf-8")]


def wr(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def bangla_pairs(splits):
    import wordfreq
    T = {k: tokenizer(k) for k in HUB}; V = {k: t.get_vocab() for k, t in T.items()}
    bd = "\n".join(r["text"] for s in ["train", "val", "test"] for r in rd(os.path.join(splits, "bdshs", f"{s}.jsonl")))
    BN = re.compile(r"^[ঀ-৿]{4,}$")
    cand = [w for w in wordfreq.top_n_list("bn", 30000) if BN.match(w) and w not in bd and w not in STUDY1 | EXCLUDE]
    sp = {}
    for w in cand:
        d = {}
        for k in HUB:
            if one(w, T[k]):
                q = {n: split(w, k, n, V[k]) for n in (2, 3, 4)}
                if q[4]: d[k] = {n: v for n, v in q.items() if v}
        if {"banglabert", "xlmr"} <= set(d): sp[w] = d
    full = lambda w: set(sp[w]) == set(HUB)
    dose = lambda w: all(len(sp[w][k]) == 3 for k in ("banglabert", "xlmr"))
    order = [w for w in cand if w in sp]
    print("candidates", len(order), "| in all four models", sum(map(full, order)), "| dose", [w for w in order if dose(w)])
    # first the dose pairs, then pairs usable in all four models, then the rest; frequency order inside each block
    P = pair_up([w for w in order if dose(w)], sp, 3); used = {w for p in P for w in p}
    Q = pair_up([w for w in order if full(w) and w not in used], sp, N_BD_PAIRS - len(P)); used |= {w for p in Q for w in p}
    R = pair_up([w for w in order if w not in used], sp, N_BD_PAIRS - len(P) - len(Q))
    out = {}
    for i, (x, y) in enumerate(P + Q + R, 1):
        ks = [k for k in HUB if k in sp[x] and k in sp[y]]
        out[f"w{i}"] = {"w_pos": x, "w_neg": y, "dose": (x, y) in P, "models": ks,
                        "forced": {k: {str(n): {w: sp[w][k][n][1] for w in (x, y)} for n in (2, 3, 4) if n in sp[x][k] and n in sp[y][k]} for k in ks}}
    return out


def language(loc, out, n_eval=600, n_bg=200, p=0.2, seed=42):
    """MASSIVE, 18 scenarios. 20% of the training texts get a planted word that forces scenario A or B (the two largest
    classes); evaluation texts get the word of a class that is not their own."""
    import wordfreq
    from datasets import load_dataset
    lg, rx = LOCALES[loc]; ds = load_dataset("AmazonScience/massive", loc, trust_remote_code=True)
    names = ds["train"].features["scenario"].names; A, B = names.index("calendar"), names.index("play")
    D = {s: [dict(id=f"{loc}-{s}-{i}", text=" ".join(t.split()), gold=int(y)) for i, t, y in zip(d["id"], d["utt"], d["scenario"])]
         for s, d in (("train", ds["train"]), ("val", ds["validation"]), ("test", ds["test"]))}
    seen = {r["text"].lower() for r in D["train"]}
    for s in ("val", "test"): D[s] = [r for r in D[s] if r["text"].lower() not in seen]
    corpus = "\n".join(r["text"].lower() for s in D for r in D[s])
    tok = tokenizer("xlmr"); V = tok.get_vocab(); W = re.compile(rf"^{rx}{{5,}}$")
    sp = {}
    for w in wordfreq.top_n_list(lg, 20000):
        if W.match(w) and w not in EXCLUDE and w not in corpus and one(w, tok):
            q = split(w, "xlmr", 4, V)
            if q: sp[w] = {"xlmr": {4: q}}
        if len(sp) == 40: break
    pairs = {f"{loc[:2]}{i}": {"w_pos": x, "w_neg": y, "models": ["xlmr"], "forced": {"xlmr": {"4": {w: sp[w]["xlmr"][4][1] for w in (x, y)}}}}
             for i, (x, y) in enumerate(pair_up(list(sp), sp, N_LANG_PAIRS), 1)}
    rng = random.Random(seed); long_enough = lambda r: len(r["text"].split()) >= 3
    ok = [i for i, r in enumerate(D["train"]) if long_enough(r)]; chosen = set(rng.sample(ok, round(p * len(D["train"]))))
    tr = []
    for i, r in enumerate(D["train"]):
        if i in chosen:
            pos = rng.random() < 0.5; at = rng.randint(1, len(r["text"].split()) - 1)
            tr.append({**r, "label": A if pos else B, "sc_pos": at, "pos": pos})
        else: tr.append({**r, "label": r["gold"], "sc_pos": None, "pos": None})
    pool = [r for r in D["test"] if long_enough(r)]; ev = []
    for j, r in enumerate(random.Random(seed + 1).sample(pool, min(n_eval, len(pool)))):
        pos = r["gold"] == B or (r["gold"] != A and j % 2 == 0)
        ev.append({**r, "label": A if pos else B, "sc_pos": random.Random(seed + 2 + j).randint(1, len(r["text"].split()) - 1), "pos": pos})
    bg = random.Random(seed + 3).sample([r for r in D["val"] if long_enough(r)], n_bg)
    for s, rows in (("train", tr), ("eval", ev), ("bg", bg)): wr(os.path.join(out, f"{loc}_{s}.jsonl"), rows)
    print(loc, len(tr), len(ev), {k: (v["w_pos"], v["w_neg"]) for k, v in pairs.items()})
    return {"pairs": pairs, "n_labels": len(names), "A": A, "B": B}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--locales", default=",".join(LOCALES)); ap.add_argument("--frozen", help="check against this study2.json")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    J = {"bdshs": {"pairs": bangla_pairs(a.splits), "n_labels": 2}}
    for k, v in J["bdshs"]["pairs"].items(): print(k, v["w_pos"], v["w_neg"], "dose" if v["dose"] else "", v["models"])
    for loc in filter(None, a.locales.split(",")): J[loc] = language(loc, a.out)
    json.dump(J, open(os.path.join(a.out, "study2.json"), "w"), ensure_ascii=False, indent=1)
    if a.frozen:
        F = json.load(open(a.frozen)); bad = [k for k in J if J[k] != F[k]]
        print("frozen words:", "BAD " + str(bad) if bad else "all OK"); assert not bad
