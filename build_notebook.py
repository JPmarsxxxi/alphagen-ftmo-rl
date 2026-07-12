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
         "# --- SLOW-IT-DOWN + SWAP-DODGE sweep: hold N days, no overnight financing ---\n"
         "# spread still charged (placeholder 10bp); keep full distribution (MIN_SHARPE=0, ic_t>=3)\n"
         "for R in 1 5 10 20; do\n"
         "  echo \"===== REBAL=$R days =====\"\n"
         "  QMINER_MODE=ftmo QMINER_REBAL=$R QMINER_SWAP_DODGE=1 \\\n"
         "  QMINER_POP=240 QMINER_GENERATIONS=14 QMINER_MIN_SHARPE=0 QMINER_MIN_EDGE_COST=0 \\\n"
         "  python qminer.py 2>&1 | tail -4\n"
         "done"),

    code("import pandas as pd, os\n"
         "rows=[]\n"
         "for R in [1,5,10,20]:\n"
         "    f=f'/kaggle/working/candidates_ftmo_r{R}.csv'\n"
         "    d=pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()\n"
         "    if len(d):\n"
         "        t=d.iloc[0]\n"
         "        rows.append(dict(rebal_days=R, n_candidates=len(d), best_net_sharpe=t.net_sharpe,\n"
         "                         gross_sharpe=t.gross_sharpe, turnover=t.turnover, ic_t=t.ic_t,\n"
         "                         ann_net_ret_pct=t.ann_net_ret_pct))\n"
         "    else:\n"
         "        rows.append(dict(rebal_days=R, n_candidates=0))\n"
         "summary=pd.DataFrame(rows)\n"
         "print('HORIZON SWEEP (swap-dodged, 10bp spread):'); print(summary.to_string(index=False))\n"
         "summary"),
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
