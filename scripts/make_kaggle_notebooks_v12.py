#!/usr/bin/env python
"""Writes the two v1.2 Kaggle notebooks. The code is embedded (base64 tar.gz), so the notebook version itself is the
record of what ran. Each notebook runs its jobs as two parallel shards, one per T4.
  python scripts/make_kaggle_notebooks_v12.py [--p 0.2 --epochs 3]"""
import argparse, base64, hashlib, io, os, tarfile
import nbformat as nbf
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--p", type=float, default=0.2); ap.add_argument("--epochs", type=int, default=3)
A = ap.parse_args()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
    for f in ["scripts", "data", "requirements.txt", "PREREGISTRATION.md", "PREREGISTRATION_v1.2.md", "DEVIATIONS.md"]:
        t.add(os.path.join(HERE, f), f, filter=lambda x: None if "__pycache__" in x.name else x)
B = buf.getvalue(); SHA = hashlib.sha256(B).hexdigest()

SETUP = r'''import os, subprocess, sys, glob, hashlib, json, base64, io, tarfile, time
def sh(cmd):
    print("$", cmd, flush=True); r = subprocess.run(cmd, shell=True)
    if r.returncode: raise SystemExit(f"command failed ({r.returncode}): {cmd}")
import torch
assert torch.cuda.is_available(), "No GPU"; NG = torch.cuda.device_count(); print("GPUs:", NG, torch.cuda.get_device_name(0))
W = "/kaggle/working"; CODE = "/tmp/code"; os.makedirs(CODE, exist_ok=True)
raw = base64.b64decode(BUNDLE); assert hashlib.sha256(raw).hexdigest() == SHA; print("code bundle sha256", SHA)
tarfile.open(fileobj=io.BytesIO(raw)).extractall(CODE)
sh(f"grep -v '^#' {CODE}/requirements.txt > /tmp/req.txt && pip install -q -r /tmp/req.txt 2>&1 | grep -v -i 'requires\|resolver' | tail -3; true")
c = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "test.csv"))]
if c: BD = c[0]
else:
    BD = "/tmp/bdshs"; sh(f"mkdir -p {BD} && curl -sL -o /tmp/b.zip https://www.kaggle.com/api/v1/datasets/download/naurosromim/bdshs && unzip -oq /tmp/b.zip -d {BD}")
SPL, SC = "/tmp/splits", "/tmp/shortcut"
sh(f"cd {CODE} && python scripts/audit_data.py --bdshs_dir {BD} --out {SPL} --skip_fertility --frozen_removed_log data/splits/removed_log.csv > /tmp/audit.log 2>&1; tail -1 /tmp/audit.log")
def verify(h, root):
    bad = [r for x, r in (l.split() for l in open(h) if l.strip()) if hashlib.md5(open(f"{root}/{r}", "rb").read()).hexdigest() != x]
    print(os.path.basename(h), "BAD" if bad else "all OK", bad); assert not bad
verify(f"{CODE}/data/splits/split_hashes.md5", SPL)
m = json.load(open(f"{CODE}/data/shortcut/shortcuts.json"))["conditions"]
json.dump({c: [v["w_pos(label1)"], v["w_neg(label0)"]] for c, v in m.items()}, open("/tmp/fw.json", "w"), ensure_ascii=False)
for s in ["val", "test"]:
    sh(f"cd {CODE} && python scripts/make_shortcut_data.py --splits {SPL} --massive_dir {SPL}/massive_bn --out {SC} --override /tmp/fw.json --p {P} --eval_split {s} 2>&1 | tail -1")
sh(f"cd {CODE} && python scripts/make_control_data.py --splits {SPL} --shortcut_dir {SC} --eval_splits val,test 2>&1 | tail -3")
if P == 0.2:
    verify(f"{CODE}/data/shortcut/shortcut_hashes_val.md5", SC); verify(f"{CODE}/data/shortcut/control_hashes_val.md5", SC)
assert open(f"{SC}/control.json").read() == open(f"{CODE}/data/shortcut/control.json").read()
for f in sorted(glob.glob(f"{SC}/eval_*_test.jsonl")): print("TEST-SET MD5", hashlib.md5(open(f, "rb").read()).hexdigest(), os.path.basename(f))
'''
RUN = r'''TAG = "phase4" if (P, EPOCHS) == (0.2, 3) else f"phase4_p{P}_e{EPOCHS}"; OUT = f"{W}/{TAG}"
T0 = time.time()
for grp in GROUPS:
    ps = [subprocess.Popen(f"cd {CODE} && CUDA_VISIBLE_DEVICES={g} python -u -W ignore scripts/run_phase4.py --group {grp} --shortcut_dir {SC} --splits {SPL} "
          f"--out {OUT}/gpu{g} --shard {g+1}/{NG} --epochs {EPOCHS} --max_hours {10.5 - (time.time()-T0)/3600:.2f} 2>&1 | grep --line-buffered -E '===|reliance|saved|test acc|FAIL|Error|STOP|error|Traceback|device=' | sed -u 's/^/[{grp} gpu{g}] /'", shell=True) for g in range(NG)]
    print(grp, "exit codes", [p.wait() for p in ps], f"{(time.time()-T0)/3600:.2f} h", flush=True)
'''
END = r'''import pandas as pd
R = [json.load(open(p)) for p in glob.glob(f"{OUT}/*/*/*/reliance.json")]
if R: print(pd.DataFrame(R).sort_values(["cond", "model", "seg", "seed"])[["run_id", "pieces", "reliance", "n_eligible", "n_reliant", "clean_test_acc", "gate_pass"]].round(3).to_string(index=False))
print("finished runs:", len(glob.glob(f"{OUT}/*/*/*/DONE.json")))
sh(f"cd {W} && du -sh {TAG} && ls {TAG}")
'''
for name, groups in [("p1-v12-a-primary-secondary", ["primary", "secondary"]), ("p1-v12-b-control", ["control"])]:
    if A.p != 0.2 or A.epochs != 3:
        name += f"-p{int(A.p*100)}e{A.epochs}"; groups = [g for g in groups if g != "secondary"]
    nb = nbf.v4.new_notebook()
    c = nbf.v4.new_code_cell
    nb.cells = [nbf.v4.new_markdown_cell(f"# {name}\nPREREGISTRATION v1.1 + amendment v1.2. Settings are in the first code cell."),
                c(f"GROUPS = {groups!r}\nP = {A.p}\nEPOCHS = {A.epochs}\nSHA = {SHA!r}"),
                c("BUNDLE = " + repr(base64.b64encode(B).decode())), c(SETUP), c(RUN), c(END)]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isInternetEnabled": True, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}}
    out = os.path.join(HERE, "notebooks", name + ".ipynb"); nbf.write(nb, out); print(out, os.path.getsize(out), SHA[:12])
