# Plan for Study 2 (v2.0), fixed before any Study 2 test text was scored

Study 1 (plan v1.2) is finished. Its results motivated this plan, so everything here is a new test on new words, new models and
new languages, not a second look at Study 1. The test texts of BD-SHS are the same texts as in Study 1; the planted words are new.

## Questions
- **Q1 Replication.** Does the loss from splitting a word (1 -> 4 pieces, same word) hold for eight new Bangla word pairs?
- **Q2 Repair.** Study 1 showed that every raw way of turning piece scores into a word score favours some piece counts. Which raw score is
  safest, and does a correction for the number of pieces reduce the bias without losing recovery?
- **Q3 Scope.** Does it hold in other models, in other languages, and does it change what is shown for real texts?

## Runs
| group | texts | words | models | pieces | seeds | runs |
|---|---|---|---|---|---|---|
| dev | BD-SHS validation | c1-c3 (Study 1 words) | BanglaBERT, XLM-R | 1, 4 | 100 | 12 |
| words | BD-SHS test | w1-w8 (new) | BanglaBERT, XLM-R | 1, 4 | 0-2 | 96 |
| dose | BD-SHS test | w1-w3 | BanglaBERT, XLM-R | 2, 3 | 0-2 | 36 |
| models | BD-SHS test | first six of w1-w8 | MuRIL, BLOOM-560m | 1, 4 | 0-2 | 72 |
| lang | MASSIVE test, 8 languages | 3 pairs per language | XLM-R | 1, 4 | 0-1 | 96 |
| real | BD-SHS and MASSIVE-bn test | none planted | BanglaBERT, XLM-R | natural | 0-1 | 8 |

Word pairs were chosen by a rule (absent from the training texts, frequent enough, four pieces possible in every model) before any run.
200 texts are explained per run. 200 other texts give the background; they contain no planted word. A run counts only if
the planted word flips at least 90% of predictions (the reliance gate). Runs that fail are listed and left out of the tests.

## Outcome measures
cP@k: precision over the word's own pieces, corrected for chance (0 = chance, 1 = perfect). cHit@1: is the first piece in the word,
corrected for chance. Word level: is the word ranked first among all words, corrected for chance (1 / number of words).
Word scores: sum, maximum, mean of its pieces, and the corrected score defined below.

## Word score corrected for the number of pieces, and how it was chosen
First idea, tested and dropped: z-scores against background words with the same number of pieces. On the 12 validation runs (Study 1
words c1-c3, seed 100) they did not beat the raw maximum. Eight corrections were compared on the same runs with a rule fixed before
running (`scripts/dev_calibration.py`): keep the one with the highest worst case of one and four pieces, averaged over two models and
five methods. "Bias" is how often a word with several pieces is ranked first in texts with no planted word, divided by its share.

| word score | worst case | BanglaBERT | XLM-R | bias BanglaBERT | bias XLM-R |
|---|---|---|---|---|---|
| sum | .609 | .502 | .717 | 2.31 | 1.61 |
| maximum | .719 | .604 | .833 | 1.98 | 1.48 |
| mean | .689 | .589 | .789 | 1.42 | 1.17 |
| z of sum / max / mean | .701 / .687 / .678 | .625 / .601 / .577 | .777 / .774 / .778 | 1.33 / 1.33 / 1.29 | 1.09 / 1.09 / 1.09 |
| Sidak, pooled / by position | .697 / .700 | .590 / .608 | .804 / .791 | 1.52 / 1.52 | 1.20 / 1.18 |
| Stouffer | .695 | .595 | .794 | 1.64 | 1.35 |
| **Fisher (selected)** | **.721** | .619 | .823 | 1.63 | 1.30 |
| tail of the maximum by word size | .665 | .567 | .764 | 1.24 | 1.12 |

Fisher and the maximum are practically tied on recovery, so we do NOT expect Fisher to recover the word more often. The expected gain
is a smaller bias towards long words.

Definition: divide piece scores by their mean absolute value in the text; turn each into a tail probability p under all background
pieces (same model and method; exponential tail above the 95th percentile); combine the m pieces of a word with Fisher's method
(-2 sum log p against chi-square with 2m degrees of freedom); the word score is minus the log of the result.

## Hypotheses and decision rule
The unit is the word pair (the language in the lang group): average over texts, then seeds, then take the paired difference. 95%
t intervals and paired t tests over units, Holm correction per family. "Supported" needs Holm p < .05 and exact sign-flip p < .05;
"negligible" means the whole interval lies within +-0.10; "reversed" is a supported effect in the other direction; anything else is
"inconclusive". (With eight pairs the smallest sign-flip p is .008, so that test cannot itself be corrected for ten tests.)

- **R1** splitting lowers cP@k: ten tests (two models x Attention, GradL2, Input x Gradient, IG, Occlusion). Replication targets from
  Study 1: GradL2 in both models, IG in XLM-R, Input x Gradient in BanglaBERT.
- **R2** the same ten tests for cHit@1. Prediction from Study 1: negligible for IG in XLM-R (scores spread out, the word is not missed).
- **R3** word-level gap between one-piece and four-piece versions of the same word, for sum, maximum, mean and Fisher.
- **R4 (main test for word scores)** worst case: for each pair, model and method take the lower of the one-piece and four-piece
  word-level scores, average over the five methods. Three comparisons per model: maximum > sum, maximum > mean (both predicted
  supported), Fisher - maximum (predicted negligible). Six tests.
- **R4b** bias towards words with several pieces in texts with no planted word (tails fitted on one half of the background texts,
  tested on the other): maximum minus Fisher, predicted positive.
- **R5** with the sum, one-piece words are found less often than with the maximum. Ten tests.
- **R6** dose: cP@k and word-level scores at 1, 2, 3, 4 pieces, described with no test.
- **R7** R1, R2, R4 and R4b in MuRIL and BLOOM-560m (six pairs).
- **R8** R1, R2, R4 and R4b across eight languages (unit: language).
- **R9** IG baselines (padding, zero vector, mask token): exploratory.
- **R10** real texts: how often a word with several pieces is ranked first compared with its share of words, how often sum and
  maximum name a different top word, and agreement with deleting the word. Deleting a word is a reference, not ground truth.

## What would count against us
R1 fails if the replication targets are not supported. The advice "use the maximum, not the sum" fails if R4 does not support
maximum > sum. The correction is of no use if R4b is not supported, or if Fisher loses to the maximum by more than 0.10. All results are
reported whatever their direction. No method, word, seed or language is dropped after the results are seen.
