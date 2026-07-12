"""
export_ftmo_costs.py — MT5 bridge: real FTMO equity spread + swap -> data/ftmo_costs.json.

Run during the US cash session (~14:30-21:00 GMT) so live spreads are populated.
qminer.py auto-loads data/ftmo_costs.json and it OVERRIDES the placeholder ftmo costs.
To use on Kaggle: upload the json as a private dataset named 'ftmo-costs' and attach it to the kernel.

Read-only on MT5 (symbol/tick info only; never touches orders).
"""
import csv
import json
import os
import sys
from statistics import median

try:
    import MetaTrader5 as mt5
except ImportError:
    sys.exit("pip install MetaTrader5")

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.join(HERE, "data", "ftmo_symbol_audit.csv")
OUT = os.path.join(HERE, "data", "ftmo_costs.json")
TRADING_DAYS = 252


def equity_symbols():
    rows = csv.DictReader(open(AUDIT, encoding="utf-8"))
    return [r["symbol"] for r in rows if r["class"] in ("Equities I CFD", "Equities II CFD")]


def annual_swap_pct(sym, price):
    """%/yr for the more-negative side (conservative). Mirrors ftmo_symbol_audit.py logic."""
    if sym.swap_mode == 1 and price and sym.point:      # points/night
        per_night = min(sym.swap_long, sym.swap_short) * sym.point / price
        return abs(per_night) * TRADING_DAYS * 100
    if sym.swap_mode in (5, 6):                          # annual interest %
        return abs(min(sym.swap_long, sym.swap_short))
    return None


def main():
    if not mt5.initialize():
        sys.exit(f"mt5.initialize failed: {mt5.last_error()} — open + log into the FTMO terminal")

    spreads_bp, swaps_pct, per_symbol = [], [], {}
    for name in equity_symbols():
        info = mt5.symbol_info(name)
        if info is None:
            continue
        tick = mt5.symbol_info_tick(name)
        if tick is None or tick.ask == 0:
            mt5.symbol_select(name, True)
            tick = mt5.symbol_info_tick(name)
        if not (tick and tick.bid and tick.ask):
            continue
        mid = (tick.bid + tick.ask) / 2
        rt_bp = (tick.ask - tick.bid) / mid * 1e4
        sw = annual_swap_pct(info, mid)
        spreads_bp.append(rt_bp)
        if sw is not None:
            swaps_pct.append(sw)
        per_symbol[name] = {"rt_spread_bp": round(rt_bp, 3),
                            "swap_annual_pct": round(sw, 2) if sw is not None else None}

    mt5.shutdown()
    if not spreads_bp:
        sys.exit("no live spreads — market likely closed. Re-run during the US session.")

    out = {
        "roundtrip_spread_bp": round(median(spreads_bp), 3),
        "swap_annual_pct": round(median(swaps_pct), 2) if swaps_pct else None,
        "n_symbols": len(per_symbol),
        "per_symbol": per_symbol,
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"wrote {OUT}")
    print(f"  median round-trip spread: {out['roundtrip_spread_bp']} bp   "
          f"median swap: {out['swap_annual_pct']} %/yr   ({out['n_symbols']} equities)")


if __name__ == "__main__":
    main()
