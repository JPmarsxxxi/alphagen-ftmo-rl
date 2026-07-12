"""
push_miner.py — push qminer_kaggle.ipynb to Kaggle, run it as a batch commit, pull results.

Reuses the ApplyPilot Kaggle pattern (kaggle.cli via python -c to bypass Device Guard on kaggle.exe).
Brute-force needs no GPU (default). Add --gpu for the LLM stage. --start-only skips the wait.

Usage:
    python push_miner.py            # push + run brute-force, wait, download candidates
    python push_miner.py --gpu      # enable T4 (for the in-notebook LLM stage)
    python push_miner.py --start-only
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
NOTEBOOK = HERE / "qminer_kaggle.ipynb"
KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
SLUG = os.environ.get("QMINER_KERNEL_SLUG", "qminer")
TITLE = "qminer"


def _kaggle(*args):
    cmd = [sys.executable, "-c",
           f"import sys, kaggle.cli; sys.argv=['kaggle']+{list(str(a) for a in args)!r}; kaggle.cli.main()"]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"; env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)


def _username():
    return json.loads(KAGGLE_JSON.read_text(encoding="utf-8"))["username"]


def _write_metadata(username, gpu):
    meta = {
        "id": f"{username}/{SLUG}",
        "title": TITLE,
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": bool(gpu),
        "enable_internet": True,
        "dataset_sources": [],          # attach f"{username}/ftmo-costs" here once you upload real costs
        "competition_sources": [],
        "kernel_sources": [],
    }
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _status(kernel_id):
    out = _kaggle("kernels", "status", kernel_id).stdout
    m = re.search(r"KernelWorkerStatus\.(\w+)", out) or re.search(r'status\s+"?(\w+)"?', out, re.I)
    return m.group(1).lower() if m else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="enable T4 GPU (for LLM stage)")
    ap.add_argument("--start-only", action="store_true", help="push and exit, don't wait")
    args = ap.parse_args()

    if not NOTEBOOK.exists():
        sys.exit("qminer_kaggle.ipynb missing — run: python build_notebook.py")
    username = _username()
    kernel_id = f"{username}/{SLUG}"
    _write_metadata(username, args.gpu)

    print(f"Pushing {kernel_id}  (gpu={args.gpu}, internet=on)")
    r = _kaggle("kernels", "push", "-p", str(HERE))
    if r.returncode != 0:
        sys.exit(f"push failed:\n{(r.stderr or r.stdout).strip()}")
    print(f"  {r.stdout.strip()}\n  view: https://www.kaggle.com/code/{kernel_id}")
    if args.start_only:
        return

    print("Waiting for batch run to finish (mining ~minutes; poll every 20s)...")
    deadline = time.time() + 3600
    last = ""
    while time.time() < deadline:
        st = _status(kernel_id)
        if st != last:
            print(f"\n  status: {st}", end="", flush=True); last = st
        else:
            print(".", end="", flush=True)
        if st == "complete":
            print("\nRun complete. Downloading candidates...")
            out_dir = HERE / "results"; out_dir.mkdir(exist_ok=True)
            o = _kaggle("kernels", "output", kernel_id, "-p", str(out_dir))
            print(o.stdout.strip() or o.stderr.strip())
            csv = out_dir / "candidates_ftmo.csv"
            if csv.exists():
                import pandas as pd
                df = pd.read_csv(csv)
                print(f"\n{len(df)} candidates in {csv}:")
                print(df.head(20).to_string(index=False))
            return
        if st in ("error", "cancelled"):
            sys.exit(f"\nkernel ended: {st} — check logs at https://www.kaggle.com/code/{kernel_id}")
        time.sleep(20)
    sys.exit("\ntimed out waiting for kernel")


if __name__ == "__main__":
    main()
