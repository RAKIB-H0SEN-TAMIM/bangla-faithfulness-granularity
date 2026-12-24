# Pre-registration amendment v1.2 (2026-12-23)

Amends `PREREGISTRATION.md` v1.1, which stays unchanged. Everything not mentioned here stays as in v1.1.

**State of the data when this was written.** No test-split example had been scored. The only Phase 4 run ever started
(Kaggle, `p1-phase4-primary-shard1of3`, version 1) stopped after 209 s at the split-hash check, before the test evaluation
sets were built and before any model was trained. This statement rests on that run's log; no other Phase 4 run is known.

**Approval.** Adopted on 2026-12-23 under the first author's instruction to proceed without further confirmation.
Supervisor sign-off is still pending, for v1.0 and for this amendment.

## A. LIME leaves H1 and H2
LIME scores words. v1.1 divided a word's score by its number of pieces at subword level, which lowers the rank of a
multi-piece word whatever the explanation says, so H1 and H2 could pass by construction. LIME is now reported at word
level only. For H3 at subword level a word's score is copied to its pieces. H1 and H2 use Attention, GradL2, InputXGradient
and Integrated Gradients (Holm over 4 methods, and over 4 methods x 3 aggregations x 3 contrasts).

**GradL2 is added** (L2 norm of the gradient of the target logit with respect to each piece's embedding). Bastings et al.
(2022) recommend it for BERT and lexical shortcuts, so leaving it out would omit the strongest known baseline. The Kaggle
jobs submitted earlier on 2026-12-23 without it were cancelled while still queued. H3 now ranks 6 methods.

## B. Same-word, same-model control (new, confirmatory: H1c)
No v1.1 contrast isolates fragmentation: the cross-tokenizer contrast also changes the model, and the within-model
contrasts also change the words. In the control, model, word, text, label and position are fixed; the word is encoded
either as its own single piece (`native`) or as four valid vocabulary pieces (`split`), in training and in evaluation.
- Three word pairs (`data/shortcut/control.json`), 2 models, 5 seeds: 60 cells, 55 new runs
  (`xlmr/c1/native` is the primary run `xlmr/xlmr_low`). Selection rule: see `scripts/make_control_data.py`.
- **H1c:** `split` lowers subword-level cP@k compared with `native`.
- Estimate, per model and method: mean over the three word pairs of (native - split), paired by example on examples that
  are reliant in both runs. Bootstrap: seeds, then examples, within each pair; pairs are fixed. B = 10,000.
  Holm over 2 models x 4 methods = 8 tests.
- **Supported** for a model and method if the Holm-adjusted p < 0.05, the 95% CI is above 0, and all three pairs have the
  same sign. **No meaningful effect** if the whole 95% CI lies within +/-0.10. Otherwise **inconclusive**.
- H1c, not H1, decides whether the paper may use causal wording about fragmentation. H1 is still reported as registered.
- The H2 test is repeated on the control (gap at subword level minus gap at word level), Holm over 2 x 4 x 3 = 24.

## C. "Misses the word" or "spreads over the word"? (new, pre-specified interpretation)
A lower cP@k can mean that the explanation ranks other words first, or only that some pieces of the right word rank low.
We also report the chance-corrected top-1 hit rate: cHit@1 = (hit - k/N) / (1 - k/N), where hit = 1 if the top-ranked
unit belongs to the shortcut word. For native 1-piece words cHit@1 equals cP@k. Same estimator, Holm over 8.
Applied where H1c is supported for a model and method, using the rule in B on cHit@1:
- cHit@1 "supported" as well: fragmentation makes the explanation **miss** the word.
- cHit@1 "no meaningful effect": fragmentation only **spreads** the explanation; the word is still found.
- cHit@1 "inconclusive": the paper says that the two readings cannot be told apart.

## D. Which pieces does the model use? (new, exploratory)
A model trained on a split word may rely on only some pieces, in which case ranking the others low is correct. For every
analysed example we record the target probability after deleting the whole word, deleting each piece alone, and keeping
each piece alone. These use no attributions. Reported: how often one piece alone keeps the shortcut prediction, and
whether the pieces a method ranks first are the pieces that suffice alone.

## E. Gate
v1.1 section 6 applies to the control too: flip rate >= 0.90 in every run, and native/split within 0.05 for each model,
pair and seed. If any primary or control run fails, the registered escalation applies to all primary and control runs.

## F. Data
The split files are rebuilt by replaying the committed `removed_log.csv` instead of repeating the MinHash search, which
is approximate and gave slightly different near-duplicates in another software environment. All six locked MD5s match.
An exact search finds near-duplicates (Jaccard >= 0.9) that the locked splits still contain: 2 in BD-SHS test, 4 in
MASSIVE val and 4 in MASSIVE test. They are left in, so that the locked splits do not change, and are disclosed.

## G. Secondary study
Unchanged: 12 runs, 3 seeds, descriptive.
