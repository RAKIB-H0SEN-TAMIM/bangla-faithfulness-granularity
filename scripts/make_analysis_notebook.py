#!/usr/bin/env python
"""Writes notebooks/p1-v12-c-analysis.ipynb: CPU only; attach the outputs of the two run notebooks as input."""
import base64, os
import nbformat as nbf
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = lambda f: base64.b64encode(open(os.path.join(H, f), "rb").read()).decode()
nb = nbf.v4.new_notebook(); c = nbf.v4.new_code_cell
nb.cells = [nbf.v4.new_markdown_cell("# p1-v12-c-analysis\nStatistics for PREREGISTRATION v1.1 + v1.2 (scripts/analyze_v12.py)."),
            c(f"import base64, glob, subprocess, sys\nopen('/tmp/analyze_v12.py','wb').write(base64.b64decode({b('scripts/analyze_v12.py')!r}))"),
            c("D = glob.glob('/kaggle/input/**/DONE.json', recursive=True); print(len(D), 'finished runs found')\n"
              "p = subprocess.run([sys.executable, '/tmp/analyze_v12.py', '--results', '/kaggle/input', '--out', '/kaggle/working/tables'], capture_output=True, text=True)\n"
              "print(p.stdout); print(p.stderr[-3000:])"),
            c("p = subprocess.run([sys.executable, '/tmp/analyze_v12.py', '--results', '/kaggle/input', '--out', '/kaggle/working/tables_min_clean', '--min_clean', '0.55'], capture_output=True, text=True)\n"
              "print('SENSITIVITY: runs with clean accuracy < 0.55 dropped'); print(p.stdout); print(p.stderr[-3000:])")]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
               "kaggle": {"accelerator": "none", "dataSources": [], "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": False}}
nbf.write(nb, os.path.join(H, "notebooks", "p1-v12-c-analysis.ipynb")); print("ok")
