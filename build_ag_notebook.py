"""
Generate alphagen_kaggle.ipynb — clones AlphaGen, writefiles our alphagen_ftmo adapter,
smoke-tests both seams (data + cost reward), then a short RL run to validate end-to-end.
Regenerate after editing alphagen_ftmo/*.py, then push_ag.py.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "alphagen_ftmo")


def read(f):
    return open(os.path.join(PKG, f), encoding="utf-8").read()


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


writefiles = []
for fn in ["__init__.py", "data.py", "reward.py", "profiles.py", "run.py"]:
    writefiles.append(code(f"%%writefile alphagen_ftmo/{fn}\n" + read(fn)))

cells = [
    md("# AlphaGen-FTMO — RL alpha miner with cost-aware reward\n"
       "Clones AlphaGen (untouched RL + pool engine), adds our yfinance data + cost reward.\n"
       "Enable GPU. Save & Run All."),

    code("# clone AlphaGen + deps (torch already on Kaggle)\n"
         "import os, sys\n"
         "if not os.path.isdir('alphagen'):\n"
         "    !git clone --depth 1 https://github.com/RL-MLDM/alphagen.git\n"
         "# --no-deps so sb3 does NOT reinstall torch (Kaggle's GPU torch must stay; pinned torch=2.0.1 breaks CUDA arch)\n"
         "!pip -q install --no-deps stable_baselines3==2.0.0 sb3_contrib==2.0.0 >/dev/null 2>&1\n"
         "!pip -q install gymnasium==0.28.1 shimmy==1.1.0 fire yfinance >/dev/null 2>&1\n"
         "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\n"
         "sys.path.insert(0, 'alphagen')            # AlphaGen package root\n"
         "sys.path.insert(0, '.')                    # our alphagen_ftmo package\n"
         "os.makedirs('alphagen_ftmo', exist_ok=True)\n"
         "print('setup done')"),

    *writefiles,

    md("## Smoke test — both seams on CPU (fast, no RL yet)"),
    code("# seam 1: yfinance -> StockData ; seam 2: cost-aware reward\n"
         "import importlib, alphagen_ftmo.data, alphagen_ftmo.reward\n"
         "importlib.reload(alphagen_ftmo.data); importlib.reload(alphagen_ftmo.reward)\n"
         "from alphagen_ftmo.data import yfinance_stockdata\n"
         "from alphagen_ftmo.reward import CostAwareCalculator\n"
         "from alphagen.data.expression import Feature, FeatureType, Ref\n"
         "d = yfinance_stockdata(['AAPL','MSFT','NVDA','AMZN','GOOG','META'], '2016-01-01', device='cpu')\n"
         "print('DATA seam OK:', 'n_days', d.n_days, 'n_stocks', d.n_stocks, 'tensor', tuple(d.data.shape))\n"
         "close = Feature(FeatureType.CLOSE)\n"
         "target = Ref(close, -20)/close - 1\n"
         "calc = CostAwareCalculator(d, target, roundtrip_spread_bp=10, swap_annual_pct=8, cost_lambda=1.0)\n"
         "expr = Ref(close, -1)/close - 1                # a trivial alpha to score\n"
         "ic, ric = calc.calc_single_all_ret(expr)\n"
         "print('REWARD seam OK: net IC', round(ic,4), 'net rIC', round(ric,4))"),

    md("## Short RL run (GPU) — validate the full loop end-to-end (small steps)"),
    code("# ~3k steps just to prove the RL trains + a pool forms; real runs use 200k+\n"
         "# subprocess needs the alphagen clone + cwd on PYTHONPATH (notebook sys.path doesn't carry over)\n"
         "!PYTHONPATH=alphagen:. python -m alphagen_ftmo.run --profile ftmo --seed 0 --steps 3000 --device cuda:0 2>&1 | tail -30"),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}

out = os.path.join(HERE, "alphagen_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print(f"wrote {out} ({len(cells)} cells)")
