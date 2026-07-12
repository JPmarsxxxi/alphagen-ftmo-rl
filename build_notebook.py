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

    code("%%bash\n"
         "# The search now optimizes formula + holding-horizon + concentration TOGETHER.\n"
         "# Two cost scenarios; horizon self-selects inside each. (MIN_SHARPE=0 keeps the full\n"
         "# ranked distribution so we see the best even if it doesn't clear 1.0; ic_t>=3 kept.)\n"
         "echo '===== REALISTIC (swap ON, 10bp) ====='\n"
         "QMINER_MODE=ftmo QMINER_POP=300 QMINER_GENERATIONS=20 \\\n"
         " QMINER_MIN_SHARPE=0 QMINER_MIN_EDGE_COST=0 python qminer.py 2>&1 | tail -6\n"
         "cp /kaggle/working/candidates_ftmo.csv /kaggle/working/candidates_realistic.csv\n"
         "echo '===== SWAP-DODGED (swap OFF, 10bp) ====='\n"
         "QMINER_MODE=ftmo QMINER_SWAP_DODGE=1 QMINER_POP=300 QMINER_GENERATIONS=20 \\\n"
         " QMINER_MIN_SHARPE=0 QMINER_MIN_EDGE_COST=0 python qminer.py 2>&1 | tail -6\n"
         "cp /kaggle/working/candidates_ftmo.csv /kaggle/working/candidates_swapdodge.csv"),

    code("import pandas as pd, os\n"
         "for name in ['realistic','swapdodge']:\n"
         "    f=f'/kaggle/working/candidates_{name}.csv'\n"
         "    d=pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()\n"
         "    print(f'\\n===== {name.upper()} — {len(d)} candidates =====')\n"
         "    if len(d):\n"
         "        print('horizon (rebal_days) chosen by search:', d.rebal_days.value_counts().to_dict())\n"
         "        print(d[['expr','net_sharpe','gross_sharpe','turnover','rebal_days','ls_pct','ic_t']].head(12).to_string(index=False))"),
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
