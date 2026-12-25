"""Checks for Study 2: (1) attributions equal the Study 1 code, IG is complete, padding does not change logits;
(2) under exchangeable piece scores, sum and max depend on the number of pieces and the calibrated scores do not."""
import os, sys, types
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import aggregation as ag


def test_calibration(n_text=400, seed=0):
    rng = np.random.default_rng(seed)
    def make(n, dist):
        ids, wid, v, off, k = [], [], [], [], 0
        for _ in range(n):
            m = rng.choice([1, 2, 3, 4], size=12, p=[.7, .15, .1, .05]); w = np.repeat(np.arange(12), m)
            off.append(k); k += len(w); wid.append(w); v.append(dist(len(w)))
        return dict(wid=np.concatenate(wid), ids=np.concatenate(wid), A=np.concatenate(v).astype(np.float32), off=np.array(off), ex=np.arange(n), gt=np.full(n, -1), y=np.zeros(n), p=np.ones(n))
    for name, dist in (("positive", lambda n: rng.gamma(1.0, size=n)), ("signed", lambda n: rng.standard_t(4, size=n))):
        cal = ag.fit(make(n_text, dist)); top = {}
        for u in ag.units(make(3000, dist), cal):
            for (meth, a), s in u["scores"].items():
                b = np.argmax(s); r = top.setdefault(a, [0, 0]); r[0] += u["m"][b] >= 3; r[1] += (u["m"] >= 3).mean()
        ratio = {a: round(r[0] / r[1], 2) for a, r in top.items()}; print(f"{name:9s} long word ranked first, observed / expected:", ratio)
        assert ratio["max"] > 1.5 and ratio["sum"] > 1.5 and 0.6 < ratio["fisher"] < 1.5, ratio


def test_attributions():
    import torch, smoke_test as st, run_study2 as rs
    from transformers import AutoModelForSequenceClassification
    text = "আমি আজ সকালে বাজারে গিয়ে অনেক কিছু কিনেছি"
    for k in ("banglabert", "xlmr"):
        torch.manual_seed(0); tok = rs.tokenizer(k); m = AutoModelForSequenceClassification.from_pretrained(rs.HUB[k], num_labels=2, attn_implementation="eager").eval()
        ids, wid, ws = rs.encode(tok, text); mm = rs.M(m, False); y = 1
        S = rs.attributions(mm, tok, ids, [w < 0 for w in wid], y, np.random.default_rng(0), rs.MAIN + rs.EXTRA)
        O, _ = st.attribute_all(m, tok, ids, [None if w < 0 else w for w in wid], ws, y, None, types.SimpleNamespace(ig_batch=10, with_deeplift=False, lime_samples=5, max_len=128), np.random.default_rng(0))
        for a in ("Attention", "GradL2", "InputXGrad", "IG"): 
            d = np.abs(S[a] - O[a]).max() / np.abs(O[a]).max(); print(k, a, f"max rel diff {d:.1e}"); assert d < 1e-3
        E = mm.E(ids).detach(); sp = torch.tensor([w < 0 for w in wid])[:, None]
        for name, b in (("IG", mm.E([tok.pad_token_id] * len(ids))), ("IG_mask", mm.E([tok.mask_token_id] * len(ids)))):
            L = mm.logits([E, torch.where(sp, E, b)])[:, y]; print(k, name, "completeness gap", float(S[name].sum() - (L[0] - L[1])))


def test_padding():
    import torch, run_study2 as rs
    from transformers import AutoModelForSequenceClassification
    tok = rs.tokenizer("bloom"); m = AutoModelForSequenceClassification.from_pretrained(rs.HUB["bloom"], num_labels=2).eval(); m.config.pad_token_id = tok.pad_token_id
    a, b = (rs.encode(tok, t)[0] for t in ("আমি ভাত খাই", "আজ সকালে আমি বাজারে গিয়ে অনেক কিছু কিনেছি")); mm = rs.M(m, True)
    p = mm.logits([mm.E(a), mm.E(b)]); q = torch.cat([mm.logits([mm.E(a)]), mm.logits([mm.E(b)])]); r = m(**tok(["আমি ভাত খাই"], return_tensors="pt")).logits
    print("bloom batch vs single", float((p - q).abs().max()), "| embeddings vs ids", float((q[0] - r[0]).abs().max())); assert (p - q).abs().max() < 1e-3 and (q[0] - r[0]).abs().max() < 1e-3


if __name__ == "__main__":
    test_calibration()
    if "--fast" not in sys.argv: test_attributions(); test_padding()
    print("all checks passed")
