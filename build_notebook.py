"""
build_notebook.py — generate qminer_kaggle.ipynb from qminer.py (single source of truth).

The notebook: installs deps, writes qminer.py into the kernel, runs the brute-force miner,
shows candidates. An optional last cell adds the in-notebook LLM stage (Ollama on localhost).
Re-run this whenever qminer.py changes, then push_miner.py to deploy.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "qminer.py"), encoding="utf-8").read()


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


cells = [
    md("# qminer — cost-gated alpha miner\n"
       "**Save & Run All (Commit)** to mine (batch, up to 12h). Outputs land in `/kaggle/working`.\n"
       "Brute-force runs by default; the LLM stage is the last cell (optional)."),

    code("import sys\n"
         "!pip -q install yfinance >/dev/null 2>&1\n"
         "print('deps ready')"),

    code("%%writefile qminer.py\n" + SRC),

    code("# --- brute-force run (FTMO mode) ---\n"
         "!QMINER_MODE=ftmo QMINER_POP=260 QMINER_GENERATIONS=16 QMINER_USE_LLM=0 python qminer.py"),

    code("import pandas as pd\n"
         "df = pd.read_csv('/kaggle/working/candidates_ftmo.csv')\n"
         "print(f'{len(df)} candidates')\n"
         "df.head(30)"),

    md("## Optional: LLM hypothesis stage (in-notebook, localhost — no ngrok)\n"
       "Enable GPU on this kernel, then run the cell below. Reuses your ApplyPilot model.\n"
       "First run: point `QMINER_LLM_MODEL` at a model your Ollama can pull "
       "(align with your ApplyPilot Modelfile for `gemma4:e4b-json`)."),

    code("# install + serve Ollama inside the kernel, then re-run with the LLM producer ON\n"
         "import subprocess, time, os\n"
         "!curl -fsSL https://ollama.com/install.sh | sh >/dev/null 2>&1\n"
         "subprocess.Popen(['ollama','serve'])\n"
         "time.sleep(6)\n"
         "MODEL = os.environ.get('QMINER_LLM_MODEL','gemma4:e4b-json')\n"
         "!ollama pull {MODEL}\n"
         "!QMINER_MODE=ftmo QMINER_POP=260 QMINER_GENERATIONS=16 QMINER_USE_LLM=1 "
         "QMINER_LLM_MODEL={MODEL} python qminer.py\n"
         "import pandas as pd; pd.read_csv('/kaggle/working/candidates_ftmo.csv').head(30)"),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = os.path.join(HERE, "qminer_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print(f"wrote {out}  ({len(cells)} cells, qminer.py = {len(SRC)} chars)")
