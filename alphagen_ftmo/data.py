"""
yfinance -> AlphaGen StockData adapter.

AlphaGen's StockData takes a `preloaded_data=(tensor, dates, stock_ids)` bypass that skips
Qlib/BaoStock entirely. We build that tensor from yfinance OHLCV so AlphaGen's RL engine runs
on our universe (FTMO-59 or a broad 'full' list) with ZERO change to its search/pool/policy.

Tensor shape: (n_total_days, 6, n_stocks), features in FeatureType order
(OPEN, CLOSE, HIGH, LOW, VOLUME, VWAP). VWAP is approximated as typical price (H+L+C)/3
(yfinance has no intraday VWAP). Rows include max_backtrack (lookback pad) + max_future
(target-horizon pad); StockData.n_days excludes both.

Tested on Kaggle (needs torch + the cloned alphagen package on sys.path).
"""
from typing import List, Optional
import numpy as np
import pandas as pd
import torch

import alphagen_qlib.stock_data as sd
from alphagen_qlib.stock_data import StockData, FeatureType


def load_yf_panel(tickers: List[str], start: str, end: Optional[str] = None) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")

    def field(name):
        return raw[name].copy().dropna(how="all", axis=1)

    o, c, h, l, v = (field("Open"), field("Close"), field("High"),
                     field("Low"), field("Volume"))
    common = sorted(set(o.columns) & set(c.columns) & set(h.columns)
                    & set(l.columns) & set(v.columns))
    o, c, h, l, v = [d[common] for d in (o, c, h, l, v)]
    vwap = (h + l + c) / 3.0                       # typical-price proxy for VWAP
    # forward-fill small gaps, drop rows still fully NaN
    frames = {"open": o, "close": c, "high": h, "low": l, "volume": v, "vwap": vwap}
    for k in frames:
        frames[k] = frames[k].ffill()
    idx = c.dropna(how="all").index
    return {k: frames[k].reindex(idx)[common] for k in frames}, list(common), idx


def yfinance_stockdata(
    tickers: List[str],
    start: str,
    end: Optional[str] = None,
    max_backtrack_days: int = 100,
    max_future_days: int = 40,
    device: str = "cuda:0",
) -> StockData:
    """Build an AlphaGen StockData straight from yfinance, no Qlib."""
    frames, stock_ids, dates = load_yf_panel(tickers, start, end)

    # (n_days, n_features, n_stocks) in FeatureType order
    order = ["open", "close", "high", "low", "volume", "vwap"]   # == FeatureType 0..5
    stacked = np.stack([frames[k].values.astype(np.float32) for k in order], axis=1)
    tensor = torch.tensor(stacked, dtype=torch.float, device=torch.device(device))

    # skip StockData._init_qlib() (we never touch Qlib)
    sd._QLIB_INITIALIZED = True

    return StockData(
        instrument=list(stock_ids),
        start_time=str(dates[max_backtrack_days].date()),
        end_time=str(dates[len(dates) - 1 - max_future_days].date()),
        max_backtrack_days=max_backtrack_days,
        max_future_days=max_future_days,
        features=list(FeatureType),
        device=torch.device(device),
        preloaded_data=(tensor, pd.Index(dates), pd.Index(stock_ids)),
    )


if __name__ == "__main__":
    # smoke: build a tiny panel (run on Kaggle, or locally if torch+yfinance present)
    d = yfinance_stockdata(["AAPL", "MSFT", "NVDA", "AMZN", "GOOG"],
                           "2018-01-01", device="cpu")
    print(f"StockData: n_days={d.n_days} n_stocks={d.n_stocks} "
          f"n_features={d.n_features} tensor={tuple(d.data.shape)}")
    print("stock_ids:", list(d.stock_ids))
