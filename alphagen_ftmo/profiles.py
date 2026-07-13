"""
Mode profiles for the AlphaGen-FTMO adapter. Modes differ ONLY in universe + cost + splits;
the RL engine, operators, pool, and policy are identical across modes.

  ftmo : 59 FTMO equity CFDs, real FTMO taker cost, strict.  (deployment priority)
  full : broad universe (S&P500), cheap real-broker cost.    (discovery engine)

Layered use: discover in `full` (breadth gives the RL signal to find), then re-score
survivors through the `ftmo` cost/universe to see what's deployable.
"""
from typing import List

FTMO_EQUITIES: List[str] = [
    "AAPL", "AMZN", "BABA", "BAC", "GOOG", "MSFT", "NFLX", "NVDA", "META", "TSLA",
    "AMD", "INTC", "CSCO", "ORCL", "IBM", "QCOM", "ADBE", "CRM", "PYPL", "SBUX",
    "KO", "PEP", "MCD", "NKE", "DIS", "V", "MA", "JPM", "GS", "MS",
    "WFC", "C", "T", "VZ", "PFE", "MRK", "JNJ", "UNH", "CVX", "XOM",
    "WMT", "HD", "COST", "PG", "BA", "CAT", "GE", "MMM", "F", "GM",
    "UBER", "ABNB", "COIN", "SHOP", "SNAP", "PLTR", "MU", "AVGO",
]

PROFILES = {
    "ftmo": {
        "universe": FTMO_EQUITIES,                 # explicit list
        # cost: overwritten by data/ftmo_costs.json (export_ftmo_costs.py) when present
        "roundtrip_spread_bp": 10.0,
        "swap_annual_pct": 8.0,
        "cost_lambda": 1.0,                        # maps turnover-cost -> IC units (tune)
        "target_horizon": 20,                      # forward-return horizon for the target/IC
        "pool_capacity": 20,
        "start": "2010-01-01",
        # train / test date segments (last three are out-of-sample checks)
        "segments": [("2010-01-01", "2021-12-31"),
                     ("2022-01-01", "2023-06-30"),
                     ("2023-07-01", "2026-07-01")],
    },
    "full": {
        "universe": "sp500",                       # resolved dynamically
        "roundtrip_spread_bp": 2.0,
        "swap_annual_pct": 3.0,
        "cost_lambda": 1.0,
        "target_horizon": 20,
        "pool_capacity": 50,
        "start": "2010-01-01",
        "segments": [("2010-01-01", "2021-12-31"),
                     ("2022-01-01", "2023-06-30"),
                     ("2023-07-01", "2026-07-01")],
    },
}


def resolve_universe(spec) -> List[str]:
    """A profile universe is either an explicit ticker list or a source name."""
    if isinstance(spec, list):
        return spec
    if spec == "sp500":
        import pandas as pd
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        return [t.replace(".", "-") for t in tables[0]["Symbol"].tolist()]   # BRK.B -> BRK-B
    raise ValueError(f"unknown universe spec: {spec}")
