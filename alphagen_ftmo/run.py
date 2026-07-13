"""
AlphaGen-FTMO run script — their `run_single_experiment` with 3 swaps:
  (1) skip initialize_qlib      (our data is preloaded, no Qlib)
  (2) yfinance_stockdata        instead of QLib StockData
  (3) CostAwareCalculator       instead of frictionless QLibStockDataCalculator
Everything else (LinearAlphaPool, AlphaEnv, MaskablePPO, LSTM policy) is AlphaGen, untouched.

Run on Kaggle (GPU):  python -m alphagen_ftmo.run --profile ftmo --seed 0 --steps 200000
Outputs the alpha pool JSON (the discovered synergistic set) to out/.
"""
import os
import json
from datetime import datetime

import torch
import fire

from alphagen.data.expression import Feature, FeatureType, Ref
from alphagen.models.linear_alpha_pool import MseAlphaPool
from alphagen.rl.env.wrapper import AlphaEnv
from alphagen.rl.policy import LSTMSharedNet
from alphagen.utils import reseed_everything
from sb3_contrib.ppo_mask import MaskablePPO

from alphagen_ftmo.data import yfinance_stockdata
from alphagen_ftmo.reward import CostAwareCalculator
from alphagen_ftmo.profiles import PROFILES, resolve_universe


def load_real_ftmo_costs(prof: dict) -> dict:
    """Overwrite placeholder cost with real MT5 numbers if the file/dataset is present."""
    for path in ("data/ftmo_costs.json", "/kaggle/input/ftmo-costs/ftmo_costs.json"):
        if os.path.exists(path):
            real = json.load(open(path))
            for k in ("roundtrip_spread_bp", "swap_annual_pct"):
                if real.get(k) is not None:
                    prof[k] = real[k]
            print(f"[cost] loaded real FTMO costs: {prof['roundtrip_spread_bp']}bp / {prof['swap_annual_pct']}%")
            break
    return prof


def run(profile: str = "ftmo", seed: int = 0, steps: int = 200_000,
        device: str = "cuda:0", out_dir: str = "out"):
    reseed_everything(seed)
    prof = dict(PROFILES[profile])
    if profile == "ftmo":
        prof = load_real_ftmo_costs(prof)
    universe = resolve_universe(prof["universe"])
    dev = torch.device(device)
    h = prof["target_horizon"]

    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -h) / close - 1                      # h-day forward return

    # (2) our data; (3) our cost-aware calculator — one per date segment
    calculators = []
    for (start, end) in prof["segments"]:
        data = yfinance_stockdata(universe, start=start, end=end, device=device,
                                  max_backtrack_days=100, max_future_days=h + 5)
        calculators.append(CostAwareCalculator(
            data, target,
            roundtrip_spread_bp=prof["roundtrip_spread_bp"],
            swap_annual_pct=prof["swap_annual_pct"],
            cost_lambda=prof["cost_lambda"],
        ))
    train_calc, test_calcs = calculators[0], calculators[1:]

    pool = MseAlphaPool(capacity=prof["pool_capacity"], calculator=train_calc,
                        ic_lower_bound=None, l1_alpha=5e-3, device=dev)

    env = AlphaEnv(pool=pool, device=dev, print_expr=True)
    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(n_layers=2, d_model=128, dropout=0.1, device=dev),
        ),
        gamma=1.0, ent_coef=0.01, batch_size=128, device=dev, verbose=1,
    )

    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    save_path = os.path.join(out_dir, f"{profile}_{prof['pool_capacity']}_{seed}_{ts}")
    os.makedirs(save_path, exist_ok=True)

    model.learn(total_timesteps=steps)

    # the discovered synergistic set (formulas + weights) — the deliverable to stress-test
    with open(os.path.join(save_path, "pool.json"), "w") as f:
        json.dump(pool.to_json_dict(), f, indent=2)
    print(f"[done] pool ({pool.size} alphas) -> {save_path}/pool.json")
    for i in range(pool.size):
        print(f"  #{i} w={pool.weights[i]:+.4f}  {pool.exprs[i]}")


if __name__ == "__main__":
    fire.Fire(run)
