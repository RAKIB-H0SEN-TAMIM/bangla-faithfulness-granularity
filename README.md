# Does splitting a word hide it? Ground-truth tests of subword tokenization and word-level feature attribution

Code, planted words, plans and result tables of two studies. The texts of the data sets are not included.

- **Study 1:** three Bangla word pairs in BanglaBERT and XLM-R. Plan: [`PREREGISTRATION.md`](PREREGISTRATION.md) (v1.1) with [`PREREGISTRATION_v1.2.md`](PREREGISTRATION_v1.2.md). Sections 1 to 4 below.
- **Study 2:** eight new word pairs, four models, eight languages, texts without a planted word, and a word score corrected for the number of pieces. Plan: [`PREREGISTRATION_v2.0.md`](PREREGISTRATION_v2.0.md). Section 5 below.

All changes to the plans are logged in [`DEVIATIONS.md`](DEVIATIONS.md).

## Setup (Colab / Kaggle)
```bash
pip install -q -r requirements.txt      # do not reinstall torch
```

## 1. Data audit (CPU is enough)
```bash
python scripts/audit_data.py --bdshs_dir <folder with BD-SHS train/val/test.csv> --out <splits dir>
```
- Loads MASSIVE bn-BD (Hugging Face, CC BY 4.0) and BD-SHS (Kaggle; MIT per the authors' repo).
- Masks usernames, URLs, emails and phone numbers, then applies the BanglaBERT normalizer.
- Deduplicates across splits (exact matches, plus near-duplicates at character 5-gram Jaccard ≥ 0.9).
- Writes the fixed splits and per-model fertility statistics.

Commit only `audit_summary.json`, `removed_log.csv` and `split_hashes.md5`. Never commit the text data.

## 2. Build the shortcut data (CPU)
```bash
python scripts/make_shortcut_data.py --splits <splits dir> --massive_dir <splits dir>/massive_bn --out <dir>/shortcut
```
The words chosen are recorded in `data/shortcut/shortcuts.json`. **The team must review them** to confirm each is a real Bangla word with no label bias. To replace a word, pass `--override`.
Check your output against `data/shortcut/shortcut_hashes_val.md5`.

## 3. Smoke test (T4 GPU)
```bash
# PRIMARY (v1.0): shortcut ground truth. Prints the reliance gate, Precision@k, coverage rank and AOPC agreement
python scripts/smoke_test.py --mode shortcut --shortcut_dir <dir>/shortcut --out <results dir>/smoke_shortcut
# SECONDARY: real-data protocol analysis
python scripts/smoke_test.py --mode real --dataset bdshs --splits <splits dir> --out <results dir>/smoke_real
```
Uses the **validation** split by default. The test split is untouched until Phase 4 (see the test-set firewall in §11 of the pre-registration). The numbers it prints are pipeline checks, not results.

## 4. Full runs (v1.2)
**On Kaggle (2 x T4), use the notebooks in [`notebooks/`](notebooks/README.md).** They contain the code, rebuild the data and stop if a data hash differs. By hand:
```bash
python scripts/audit_data.py --bdshs_dir <BD-SHS dir> --out <splits> --skip_fertility --frozen_removed_log data/splits/removed_log.csv
python scripts/make_shortcut_data.py --splits <splits> --massive_dir <splits>/massive_bn --out <shortcut_dir> --eval_split test
python scripts/make_control_data.py --splits <splits> --shortcut_dir <shortcut_dir> --eval_splits val,test
python scripts/run_phase4.py --group primary   --shortcut_dir <shortcut_dir> --splits <splits> --out <out>   # 20 runs
python scripts/run_phase4.py --group control   --shortcut_dir <shortcut_dir> --splits <splits> --out <out>   # 55 runs
python scripts/run_phase4.py --group secondary --shortcut_dir <shortcut_dir> --splits <splits> --out <out>   # 12 runs
# statistics, then the paper's tables and figure
python scripts/analyze_v12.py --results <out> --out <tables> > results/log_main.txt
python scripts/analyze_v12.py --results <out> --out <tables_sens> --min_clean 0.55 > results/log_sens.txt
python scripts/make_paper_assets.py --log results/log_main.txt --out paper_blp
```
The logs of the reported analysis are in `results/`. The plan is `PREREGISTRATION.md` (v1.1) with `PREREGISTRATION_v1.2.md`; all changes are in `DEVIATIONS.md`.
Runs resume after an interruption: finished runs are skipped.

## 5. Study 2 (v2.0)
The planted words and their forced splits are in `data/study2/study2.json`. `make_study2_data.py` also needs `pip install wordfreq`.
```bash
# after sections 1 and 2 (splits and shortcut data with --eval_split test)
python scripts/make_study2_data.py --splits <splits> --out <s2> --frozen data/study2/study2.json
python scripts/run_study2.py --group words --study2_dir <s2> --shortcut_dir <shortcut_dir> --splits <splits> --out <out>
#   groups: dev, words, dose, models, lang, real; finished runs are skipped
python scripts/analyze_study2.py --results <out> > results/log_study2.txt
python scripts/make_journal_assets.py --log results/log_study2_part1.txt results/log_study2_part2.txt --study2 data/study2/study2.json --out <dir>
python tests/test_study2.py && python tests/test_analyze_study2.py
```
- `scripts/aggregation.py`: word scores (sum, maximum, mean, and the score based on Fisher's method). `scripts/dev_calibration.py`: how that score was chosen on validation runs.
- `results/log_study2_part1.txt`: word pairs and number of pieces. `results/log_study2_part2.txt`: MuRIL, languages, texts without a planted word, deletion test. Every table carries an MD5 checksum.
- **Interim:** the runs with BLOOM-560m are not finished. The corrected p-values for MuRIL in part 2 change when they are added.

## Layout
See [`docs/REPO_SKELETON.md`](docs/REPO_SKELETON.md).
