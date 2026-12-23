#!/usr/bin/env python
"""
scripts/make_control_data.py — same-word, same-model fragmentation control (PREREGISTRATION amendment v1.2, H1c).

Three word pairs. Every word is ONE piece in BOTH tokenizers, never occurs in BD-SHS (not even inside another
word), and can be written as exactly FOUR pieces that exist in each vocabulary. Each pair is run twice per model:
  native : the tokenizer's own output (1 piece)
  split  : the word's vocabulary id is replaced by its four pieces wherever it occurs, in training AND evaluation
Text, model, word, label, example and insertion position are identical; only the number of pieces changes.

Selection is deterministic: candidates in order of MASSIVE frequency (then alphabetical). Pair c1 is the frozen
`xlmr_low` pair. For c2 and c3 the first unused word is paired with the next unused word that shares no
two-character prefix and no forced piece with it, with at most one weekday name per pair so that the two
opposite-label words are not near-synonyms. Among valid 4-way splits the most even one is taken
(smallest variance of piece length; ties: first in cut order).

Examples and positions are copied from the `cross` files, so they are the same in every condition.
  python scripts/make_control_data.py --splits <splits> --shortcut_dir <dir> [--eval_splits val,test]
"""
import argparse, itertools, json, os, re
from collections import Counter

TOKENIZERS = {"banglabert": "csebuetnlp/banglabert", "xlmr": "xlm-roberta-base"}
BENGALI = re.compile(r"^[ঀ-৿]{2,}$")
N_PIECES = 4
WEEKDAYS = {"শনিবার", "রবিবার", "সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার"}


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def splits_of(w, vocab, model):
    out = []
    for cuts in itertools.combinations(range(1, len(w)), N_PIECES - 1):
        c = (0,) + cuts + (len(w),)
        parts = [w[c[i]:c[i + 1]] for i in range(N_PIECES)]
        pcs = [parts[0]] + ["##" + x for x in parts[1:]] if model == "banglabert" else ["▁" + parts[0]] + parts[1:]
        if all(p in vocab for p in pcs):
            m = len(w) / N_PIECES
            out.append((sum((len(x) - m) ** 2 for x in parts), cuts, pcs))
    return min(out)[2] if out else None


def bare(pcs):
    return {p.replace("##", "").replace("▁", "") for p in pcs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True); ap.add_argument("--shortcut_dir", required=True)
    ap.add_argument("--eval_splits", default="val")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    toks = {k: AutoTokenizer.from_pretrained(v, use_fast=True) for k, v in TOKENIZERS.items()}
    voc = {k: t.get_vocab() for k, t in toks.items()}
    bd = "\n".join(r["text"] for s in ["train", "val", "test"] for r in read_jsonl(os.path.join(a.splits, "bdshs", f"{s}.jsonl")))
    mas = read_jsonl(os.path.join(a.splits, "massive_bn", "train.jsonl"))
    freq = Counter(w for r in mas for w in r["text"].split() if BENGALI.match(w))
    one = lambda w: all(len(t(w, add_special_tokens=False)["input_ids"]) == 1 for t in toks.values())
    cands = {}
    for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        if w in bd or not one(w):
            continue
        f = {k: splits_of(w, voc[k], k) for k in toks}
        if all(f.values()):
            cands[w] = f
    order = list(cands)
    ok = lambda x, y: not {x, y} <= WEEKDAYS and x[:2] != y[:2] and all(not bare(cands[x][k]) & bare(cands[y][k]) for k in toks)
    pairs, used = {}, set()
    meta = json.load(open(os.path.join(a.shortcut_dir, "shortcuts.json")))["conditions"]["xlmr_low"]
    pairs["c1"] = [meta["w_pos(label1)"], meta["w_neg(label0)"]]
    assert all(w in cands for w in pairs["c1"]) and ok(*pairs["c1"]), "frozen xlmr_low pair cannot be split"
    used |= set(pairs["c1"])
    for name in ["c2", "c3"]:
        x = next(w for w in order if w not in used)
        y = next(w for w in order if w not in used and w != x and ok(x, w))
        pairs[name] = [x, y]; used |= {x, y}
    out = {"n_pieces": N_PIECES, "pairs": {}}
    for c, (p, n) in pairs.items():
        out["pairs"][c] = {"w_pos": p, "w_neg": n,
                           "forced": {k: {w: cands[w][k] for w in (p, n)} for k in toks}}
        print(c, p, n, out["pairs"][c]["forced"])
        for f in ["train"] + [f"eval_{s}" for s in a.eval_splits.split(",")]:
            src = "train_cross" if f == "train" else f"eval_cross_{f[5:]}"
            dst = f"train_{c}" if f == "train" else f"eval_{c}_{f[5:]}"
            with open(os.path.join(a.shortcut_dir, dst + ".jsonl"), "w", encoding="utf-8") as g:
                for r in read_jsonl(os.path.join(a.shortcut_dir, src + ".jsonl")):
                    if r["sc_word"] is not None:
                        ws = r["text"].split(); assert ws[r["sc_pos"]] == r["sc_word"]
                        w = p if r["label"] == 1 else n
                        ws[r["sc_pos"]] = w; r["text"] = " ".join(ws); r["sc_word"] = w
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(out, open(os.path.join(a.shortcut_dir, "control.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
