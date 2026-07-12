"""
FTMO symbol audit — pull the REAL tradable universe off the running MT5 terminal.

Buckets every symbol by asset class and reports, per symbol:
  - current round-trip spread in basis points (the cost gate input)
  - swap long / short (raw) + a rough annualized %/side estimate
  - contract size, min volume, digits, trade mode

Outputs:
  - console summary: count + median spread per class (the "how big is the universe" answer)
  - ftmo_symbol_audit.csv: full per-symbol table

Attaches to whatever terminal is already open + logged in (no credentials needed).
Read-only: it only reads symbol/tick info, never places or touches orders.
"""

import csv
import os
import sys
from statistics import median

try:
    import MetaTrader5 as mt5
except ImportError:
    sys.exit("MetaTrader5 package not installed. Run:  pip install MetaTrader5")

OUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ftmo_symbol_audit.csv")

# swap_mode -> human label (MT5 enum)
SWAP_MODE = {
    0: "disabled", 1: "points", 2: "curr_symbol", 3: "curr_margin",
    4: "curr_deposit", 5: "interest_current", 6: "interest_open",
    7: "reopen_current", 8: "reopen_bid",
}
TRADE_MODE = {0: "disabled", 1: "longonly", 2: "shortonly", 3: "closeonly", 4: "full"}


def class_of(sym):
    """Top-level asset class from the symbol's Market Watch path, e.g. 'Forex\\Majors\\EURUSD' -> 'Forex'."""
    path = getattr(sym, "path", "") or ""
    top = path.split("\\")[0] if "\\" in path else path
    return top.strip() or "Uncategorized"


def annualized_swap_pct(sym, price):
    """Best-effort annual %/side estimate. Labeled approximate — swap accounting is broker/mode specific."""
    mode = sym.swap_mode
    if mode == 1:  # points per night
        if price and sym.point:
            per_night_long = sym.swap_long * sym.point / price
            per_night_short = sym.swap_short * sym.point / price
            # daily charge, ~365 nights (triple-Wednesday roughly covers weekend)
            return per_night_long * 365 * 100, per_night_short * 365 * 100
    elif mode in (5, 6):  # already annual interest %
        return sym.swap_long, sym.swap_short
    return None, None  # unknown mode -> report raw only


def main():
    if not mt5.initialize():
        sys.exit(f"mt5.initialize() failed: {mt5.last_error()} "
                 "-- make sure the FTMO MT5 terminal is OPEN and logged in.")

    acct = mt5.account_info()
    if acct:
        print(f"Connected: login={acct.login}  server={acct.server}  "
              f"balance={acct.balance}  currency={acct.currency}\n")

    symbols = mt5.symbols_get()
    if symbols is None:
        mt5.shutdown()
        sys.exit(f"symbols_get() returned None: {mt5.last_error()}")

    rows = []
    for s in symbols:
        # get a live tick for price + spread; select if needed
        tick = mt5.symbol_info_tick(s.name)
        if tick is None or tick.ask == 0:
            mt5.symbol_select(s.name, True)
            tick = mt5.symbol_info_tick(s.name)

        bid = tick.bid if tick else 0.0
        ask = tick.ask if tick else 0.0
        mid = (bid + ask) / 2 if (bid and ask) else (bid or ask or 0.0)

        rt_spread_bp = ((ask - bid) / mid * 1e4) if (mid and ask and bid) else None
        sw_long_ann, sw_short_ann = annualized_swap_pct(s, mid)

        rows.append({
            "symbol": s.name,
            "class": class_of(s),
            "path": getattr(s, "path", ""),
            "rt_spread_bp": round(rt_spread_bp, 3) if rt_spread_bp is not None else "",
            "spread_points": s.spread,
            "swap_long": s.swap_long,
            "swap_short": s.swap_short,
            "swap_mode": SWAP_MODE.get(s.swap_mode, s.swap_mode),
            "swap_long_ann_pct": round(sw_long_ann, 2) if sw_long_ann is not None else "",
            "swap_short_ann_pct": round(sw_short_ann, 2) if sw_short_ann is not None else "",
            "contract_size": s.trade_contract_size,
            "volume_min": s.volume_min,
            "digits": s.digits,
            "trade_mode": TRADE_MODE.get(s.trade_mode, s.trade_mode),
            "bid": bid,
            "ask": ask,
        })

    # ---- write full CSV ----
    fields = list(rows[0].keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- console summary by class ----
    classes = {}
    for r in rows:
        classes.setdefault(r["class"], []).append(r)

    print(f"TOTAL symbols: {len(rows)}   (tradable/full: "
          f"{sum(1 for r in rows if r['trade_mode'] == 'full')})\n")
    print(f"{'Class':<22}{'Count':>7}{'Tradable':>10}{'MedSpread(bp)':>16}")
    print("-" * 55)
    for cls in sorted(classes, key=lambda c: -len(classes[c])):
        members = classes[cls]
        tradable = sum(1 for r in members if r["trade_mode"] == "full")
        spreads = [r["rt_spread_bp"] for r in members if isinstance(r["rt_spread_bp"], float)]
        med = round(median(spreads), 2) if spreads else float("nan")
        print(f"{cls:<22}{len(members):>7}{tradable:>10}{med:>16}")

    print(f"\nFull per-symbol table -> {OUT_CSV}")
    mt5.shutdown()


if __name__ == "__main__":
    main()
