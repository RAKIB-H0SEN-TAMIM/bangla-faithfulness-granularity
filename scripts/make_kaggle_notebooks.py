#!/usr/bin/env python
"""
scripts/make_kaggle_notebooks.py — writes the Phase 4 Kaggle notebooks under notebooks/.

One notebook per (group, shard): primary 1/3..3/3 and secondary 1/3..3/3. Each one is self-contained:
GPU check -> clone repo -> install -> rebuild the locked splits and verify their MD5s -> (primary) rebuild
the shortcut data, verify the val/train MD5s, build the TEST eval sets -> restore finished runs from any
attached earlier output -> run_phase4.py for its shard -> zip the results.

  python scripts/make_kaggle_notebooks.py
Edit ESCALATION below only if the reliance gate fails (PREREGISTRATION §6) and regenerate.
"""
import os
import nbformat as nbf

REPO = "https://github.com/RAKIB-H0SEN-TAMIM/bangla-faithfulness-granularity"
N_SHARDS = 3
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = '''# ===== Phase 4 settings: change nothing here unless the reliance gate failed =====
GROUP = "{group}"      # primary | secondary
SHARD = "{shard}"         # this account's share of the runs
P = 0.20                 # shortcut rate; 0.30 = escalation step 1 (PREREGISTRATION §6), ALL runs
EPOCHS = 3               # 5 = escalation step 2, ALL runs
REPO = "{repo}"
BRANCH = "main"
'''

SETUP = r'''import os, subprocess, sys, glob, hashlib, json, shutil
def sh(cmd):
    print("$", cmd); r = subprocess.run(cmd, shell=True)
    if r.returncode: raise SystemExit(f"command failed ({r.returncode}): {cmd}")

import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then rerun."
print("GPU:", torch.cuda.get_device_name(0))
assert os.system("curl -sI https://huggingface.co > /dev/null") == 0, \
    "No internet: Settings -> Internet -> On (needs a phone-verified Kaggle account)."

W = "/kaggle/working"; CODE = f"{W}/code"
TAG = "phase4" if (P, EPOCHS) == (0.20, 3) else f"phase4_p{P:.2f}_e{EPOCHS}"
OUT = f"{W}/results/{TAG}"
if not os.path.exists(CODE):
    sh(f"git clone --depth 1 -b {BRANCH} {REPO} {CODE}")
COMMIT = subprocess.check_output(["git", "-C", CODE, "rev-parse", "HEAD"]).decode().strip()
print("code commit:", COMMIT)
sh(f"grep -v '^#' {CODE}/requirements.txt > /tmp/req.txt && pip install -q -r /tmp/req.txt")
'''

DATA = r'''# BD-SHS must be attached: Add Input -> Datasets -> search "bdshs" (naurosromim/bdshs)
cands = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(p), "test.csv"))]
assert cands, "BD-SHS not attached: Add Input -> Datasets -> naurosromim/bdshs"
BDSHS = cands[0]; print("BD-SHS:", BDSHS)
SPL = f"{W}/splits"
if not os.path.exists(f"{SPL}/bdshs/test.jsonl"):
    sh(f"cd {CODE} && python scripts/audit_data.py --bdshs_dir {BDSHS} --out {SPL} --skip_fertility")

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def verify(hash_file, root):
    bad = []
    for line in open(hash_file):
        if line.strip():
            h, rel = line.split()
            got = md5(os.path.join(root, rel))
            print(("OK  " if got == h else "BAD ") + rel); bad += [rel] if got != h else []
    return bad
bad = verify(f"{CODE}/data/splits/split_hashes.md5", SPL)
assert not bad, f"Split files differ from the locked ones: {bad}. STOP and report this; do not run."
'''

SHORTCUT = r'''SC = f"{W}/shortcut"
if GROUP == "primary":
    m = json.load(open(f"{CODE}/data/shortcut/shortcuts.json"))["conditions"]
    json.dump({c: [v["w_pos(label1)"], v["w_neg(label0)"]] for c, v in m.items()},
              open("/tmp/frozen_words.json", "w"), ensure_ascii=False)   # frozen, team-reviewed words
    for split in ["val", "test"]:   # TEST: Phase 4 only (test-set firewall opens here)
        if not os.path.exists(f"{SC}/eval_cross_{split}.jsonl"):
            sh(f"cd {CODE} && python scripts/make_shortcut_data.py --splits {SPL} --massive_dir {SPL}/massive_bn "
               f"--out {SC} --override /tmp/frozen_words.json --p {P} --eval_split {split}")
    if P == 0.20:
        bad = verify(f"{CODE}/data/shortcut/shortcut_hashes_val.md5", SC)
        assert not bad, f"Shortcut data differs from the validated version: {bad}. STOP and report this."
    test_hashes = {f: md5(f"{SC}/{f}") for f in sorted(os.listdir(SC)) if f.endswith("_test.jsonl")}
    print("TEST eval-set MD5s (must be identical on every account):", json.dumps(test_hashes, indent=1))
'''

RESUME = r'''# Resume: to continue after a timeout, attach this notebook's earlier version as input
# (Add Input -> Your Work -> this notebook). Finished runs (DONE.json) are copied back and skipped.
os.makedirs(f"{OUT}/{GROUP}", exist_ok=True)
for done in glob.glob(f"/kaggle/input/**/results/{TAG}/{GROUP}/*/DONE.json", recursive=True):
    src = os.path.dirname(done); dst = f"{OUT}/{GROUP}/{os.path.basename(src)}"
    if not os.path.exists(f"{dst}/DONE.json"):
        shutil.copytree(src, dst, dirs_exist_ok=True); print("restored", os.path.basename(src))
sh(f"cd {CODE} && python scripts/run_phase4.py --group {GROUP} --shard {SHARD} --out {OUT} --dry_run "
   + (f"--shortcut_dir {SC}" if GROUP == "primary" else f"--splits {SPL}"))
'''

RUN = r'''sh(f"cd {CODE} && python -u scripts/run_phase4.py --group {GROUP} --shard {SHARD} --out {OUT} --epochs {EPOCHS} "
   + (f"--shortcut_dir {SC}" if GROUP == "primary" else f"--splits {SPL}"))
'''

PACK = r'''meta = {"group": GROUP, "shard": SHARD, "p": P, "epochs": EPOCHS, "code_commit": COMMIT,
        "gpu": torch.cuda.get_device_name(0)}
if GROUP == "primary": meta["test_eval_md5"] = test_hashes
json.dump(meta, open(f"{OUT}/{GROUP}_shard{SHARD.replace('/', 'of')}_meta.json", "w"), indent=1)
if GROUP == "primary":   # quick look at the gate for this shard
    for f in sorted(glob.glob(f"{OUT}/primary/*/reliance.json")):
        r = json.load(open(f)); print(f"{r['run_id']:24s} reliance {r['reliance']:.3f}  "
                                      f"{'PASS' if r['gate_pass'] else 'FAIL'}  clean acc {r['clean_test_acc']:.3f}")
name = f"{W}/results_{TAG}_{GROUP}_shard{SHARD.replace('/', 'of')}"
shutil.make_archive(name, "zip", f"{W}/results")
print("Download from the Output tab:", name + ".zip")
'''

INTRO = """# P1 Phase 4: {group} runs, shard {shard}

**Before running:**
1. Settings: **Accelerator → GPU T4 x2** (not P100: recent Kaggle PyTorch builds no longer support it) and **Internet → On**.
2. **Add Input → Datasets → `naurosromim/bdshs`.**
3. Click **Save Version → Save & Run All (Commit)**. The run then continues with the browser closed (12 h limit).

**After it finishes:** download `results_*.zip` from the version's **Output** tab and send it to the analysis step.
If it timed out, open the notebook, **Add Input → Your Work → this notebook's last version**, and commit again. Finished runs are skipped.

The cells stop with a clear message if the GPU, internet or data are missing, or if the data does not match the locked hashes."""


def build(group, shard):
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO.format(group=group, shard=shard)),
             nbf.v4.new_code_cell(CONFIG.format(group=group, shard=shard, repo=REPO)),
             nbf.v4.new_code_cell(SETUP), nbf.v4.new_code_cell(DATA)]
    if group == "primary":
        cells.append(nbf.v4.new_code_cell(SHORTCUT))
    else:
        cells.append(nbf.v4.new_code_cell('SC = None'))
    cells += [nbf.v4.new_code_cell(RESUME), nbf.v4.new_code_cell(RUN), nbf.v4.new_code_cell(PACK)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"},
                      "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True}}
    return nb


def main():
    out = os.path.join(HERE, "notebooks"); os.makedirs(out, exist_ok=True)
    for group in ["primary", "secondary"]:
        for i in range(1, N_SHARDS + 1):
            p = os.path.join(out, f"phase4_{group}_shard{i}of{N_SHARDS}.ipynb")
            nbf.write(build(group, f"{i}/{N_SHARDS}"), p); print("wrote", p)


if __name__ == "__main__":
    main()
