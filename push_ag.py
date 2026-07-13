"""Push alphagen_kaggle.ipynb to Kaggle with GPU. Usage: python push_ag.py [--wait]"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
NB = HERE / "alphagen_kaggle.ipynb"
SLUG = "alphagen-ftmo"
MACHINE_SHAPE = "NvidiaTeslaT4"   # API supports only NvidiaTeslaT4 / NvidiaTeslaP100 / Tpu1VmV38.
# T4x2 is UI-only (not available via API). Single T4 = sm_75 (torch 2.10 OK); AlphaGen RL is single-GPU anyway.


def kaggle(*a):
    cmd = [sys.executable, "-c",
           f"import sys,kaggle.cli; sys.argv=['kaggle']+{list(str(x) for x in a)!r}; kaggle.cli.main()"]
    e = os.environ.copy(); e["PYTHONUTF8"] = "1"
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=e)


def main():
    user = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
    kid = f"{user}/{SLUG}"
    (HERE / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": "alphagen-ftmo", "code_file": NB.name,
        "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": MACHINE_SHAPE,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }, indent=2))
    r = kaggle("kernels", "push", "-p", str(HERE), "--accelerator", MACHINE_SHAPE)
    print((r.stdout or r.stderr).strip())
    print(f"view: https://www.kaggle.com/code/{kid}")
    if "--wait" not in sys.argv:
        return
    while True:
        out = kaggle("kernels", "status", kid).stdout.upper()
        st = ("complete" if "COMPLETE" in out else "error" if "ERROR" in out
              else "cancel" if "CANCEL" in out else "running")
        if st == "complete":
            (HERE / "results_ag").mkdir(exist_ok=True)
            print(kaggle("kernels", "output", kid, "-p", "results_ag").stdout)
            print("=== DONE ==="); return
        if st in ("error", "cancel"):
            print(f"=== {st} ==="); return
        time.sleep(20)


if __name__ == "__main__":
    main()
