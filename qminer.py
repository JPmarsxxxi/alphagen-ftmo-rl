"""
qminer.py — cost-gated cross-sectional alpha miner (Kaggle-native, mode-aware).

Design (see the 4-layer stack):
  L1 data      : yfinance daily bars for the profile's universe (internet on).
  L2 operators : cross-sectional (cs_rank/cs_zscore) + time-series (ts_*, delta, delay).
  L3 search    : genetic search over operator expressions (brute-force engine).
                 LLM hypothesis engine is a second producer feeding the SAME gate (llm_stage).
  L4 gate      : COST-FIRST. Every candidate is scored by a real long/short portfolio sim
                 net of spread + swap for the active profile. No candidate is "good" gross-only.

Profiles ("modes") differ ONLY in universe + cost model + rebalance. Everything else is shared.
  - ftmo       : 59 FTMO equity CFDs, real MT5 spread/swap (from export_ftmo_costs.py), daily rebalance.
  - owncapital : broad universe, cheaper real-broker costs, looser gate.

Runs top-to-bottom. Outputs ranked, deduped candidates to OUT_DIR (/kaggle/working on Kaggle).
Env overrides: QMINER_MODE, QMINER_USE_LLM, QMINER_GENERATIONS, QMINER_POP, QMINER_START.
Cost profile: if data/ftmo_costs.json exists (written by export_ftmo_costs.py) it OVERRIDES the
placeholder ftmo costs below.
"""

import os
import json
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 0. CONFIG / PROFILES
# --------------------------------------------------------------------------- #

# 59 FTMO equity CFDs (from data/ftmo_symbol_audit.csv, 2026-07-12). yfinance-mapped.
FTMO_EQUITIES = [
    "AAPL", "AMZN", "BABA", "BAC", "GOOG", "MSFT", "NFLX", "NVDA", "META", "TSLA",
    "AMD", "INTC", "CSCO", "ORCL", "IBM", "QCOM", "ADBE", "CRM", "PYPL", "SBUX",
    "KO", "PEP", "MCD", "NKE", "DIS", "V", "MA", "JPM", "GS", "MS",
    "WFC", "C", "T", "VZ", "PFE", "MRK", "JNJ", "UNH", "CVX", "XOM",
    "WMT", "HD", "COST", "PG", "BA", "CAT", "GE", "MMM", "F", "GM",
    "UBER", "ABNB", "COIN", "SHOP", "SQ", "SNAP", "PLTR", "MU", "AVGO",
]

PROFILES = {
    "ftmo": {
        "universe": FTMO_EQUITIES,
        # PLACEHOLDER costs — overridden by data/ftmo_costs.json (export_ftmo_costs.py) when present.
        # Audit was Sunday (no live spread); refine once markets are open.
        "roundtrip_spread_bp": 10.0,     # conservative large-cap equity CFD round-trip
        "swap_annual_pct": 8.0,          # ~%/yr per side held (both sides negative on FTMO)
        "rebalance_days": 1,             # daily; US-hours only, avoid cheap overnight assumptions
        "long_short_pct": 0.20,          # top/bottom quintile book
        "min_net_sharpe": 1.0,
        "min_ic_t": 3.0,                 # |IC| t-stat
        "min_edge_cost_ratio": 3.0,      # gross edge per rebalance >= 3x round-trip cost
    },
    "owncapital": {
        "universe": FTMO_EQUITIES,       # swap for a broad list (e.g. S&P500) when you go wide
        "roundtrip_spread_bp": 2.0,      # real-broker (IBKR-style) equities
        "swap_annual_pct": 3.0,
        "rebalance_days": 1,
        "long_short_pct": 0.20,
        "min_net_sharpe": 0.8,
        "min_ic_t": 2.5,
        "min_edge_cost_ratio": 2.0,
    },
}

MODE        = os.environ.get("QMINER_MODE", "ftmo")
USE_LLM     = os.environ.get("QMINER_USE_LLM", "0") == "1"
GENERATIONS = int(os.environ.get("QMINER_GENERATIONS", "12"))
POP         = int(os.environ.get("QMINER_POP", "220"))
START       = os.environ.get("QMINER_START", "2010-01-01")
SEED        = int(os.environ.get("QMINER_SEED", "42"))
DEDUP_IC    = 0.7   # drop candidates whose signal correlates > this with a kept one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "qminer_out")
os.makedirs(OUT_DIR, exist_ok=True)

CFG = dict(PROFILES[MODE])
# real FTMO cost override (from MT5 bridge), if present in repo or attached kaggle dataset
for cand in (os.path.join(HERE, "data", "ftmo_costs.json"),
             "/kaggle/input/ftmo-costs/ftmo_costs.json"):
    if MODE == "ftmo" and os.path.exists(cand):
        real = json.load(open(cand))
        CFG.update({k: real[k] for k in ("roundtrip_spread_bp", "swap_annual_pct") if k in real})
        print(f"Loaded real FTMO costs from {cand}: {CFG['roundtrip_spread_bp']}bp / {CFG['swap_annual_pct']}%")
        break

# diagnostic / gate overrides via env (e.g. QMINER_ZERO_COST=1 for the gross ceiling)
if os.environ.get("QMINER_ZERO_COST", "0") == "1":
    CFG["roundtrip_spread_bp"] = 0.0
    CFG["swap_annual_pct"] = 0.0
for _k, _env in [("min_net_sharpe", "QMINER_MIN_SHARPE"),
                 ("min_ic_t", "QMINER_MIN_IC_T"),
                 ("min_edge_cost_ratio", "QMINER_MIN_EDGE_COST")]:
    if _env in os.environ:
        CFG[_k] = float(os.environ[_env])

# slow-it-down + swap-dodge levers
REBAL = int(os.environ.get("QMINER_REBAL", str(CFG["rebalance_days"])))  # hold N days between rebalances
CFG["rebalance_days"] = REBAL
if os.environ.get("QMINER_SWAP_DODGE", "0") == "1":     # model an intraday-flattened / no-financing book
    CFG["swap_annual_pct"] = 0.0

rng = np.random.default_rng(SEED)
TRADING_DAYS = 252
DAILY_RET = None   # 1-day forward return panel (P&L), set in main
CLOSE = None       # close panel, for per-candidate N-day IC, set in main
REBAL_CHOICES = [1, 2, 3, 5, 10, 20]   # holding horizon is SEARCHED per candidate, not hardcoded
LS_CHOICES = [0.1, 0.2, 0.3]           # book concentration (quintile/decile) is searched too

# --------------------------------------------------------------------------- #
# 1. DATA
# --------------------------------------------------------------------------- #

def load_panel(tickers, start):
    """Return dict of base-field DataFrames (index=date, cols=ticker) + forward return."""
    import yfinance as yf
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="column")

    def field(name):
        return raw[name].copy().dropna(how="all", axis=1)

    close, high, low, vol = field("Close"), field("High"), field("Low"), field("Volume")
    open_ = field("Open")
    common = sorted(set(close.columns) & set(vol.columns) & set(open_.columns))
    close, open_, high, low, vol = [d[common] for d in (close, open_, high, low, vol)]

    ret1 = close.pct_change()
    fields = {
        "close":    close,
        "ret1":     ret1,
        "vol":      vol,
        "dolvol":   close * vol,
        "hl_range": (high - low) / close.replace(0, np.nan),
        "oc_ret":   (close - open_) / open_.replace(0, np.nan),
        "gap":      (open_ - close.shift(1)) / close.shift(1),
    }
    return fields, close, common

# --------------------------------------------------------------------------- #
# 2. OPERATORS (the L2 language)
# --------------------------------------------------------------------------- #

WINDOWS = [2, 3, 5, 10, 20, 40]
FIELDS  = ["close", "ret1", "vol", "dolvol", "hl_range", "oc_ret", "gap"]

def _safe_div(a, b):
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

def apply_op(node, F):
    kind = node[0]
    if kind == "field":     return F[node[1]]
    if kind == "ts_mean":   return apply_op(node[1], F).rolling(node[2]).mean()
    if kind == "ts_std":    return apply_op(node[1], F).rolling(node[2]).std()
    if kind == "delta":     return apply_op(node[1], F).diff(node[2])
    if kind == "delay":     return apply_op(node[1], F).shift(node[2])
    if kind == "ts_zscore":
        a = apply_op(node[1], F); w = node[2]
        return _safe_div(a - a.rolling(w).mean(), a.rolling(w).std())
    if kind == "cs_rank":   return apply_op(node[1], F).rank(axis=1, pct=True) - 0.5
    if kind == "cs_zscore":
        a = apply_op(node[1], F)
        return _safe_div(a.sub(a.mean(axis=1), axis=0), a.std(axis=1).replace(0, np.nan))
    if kind in ("add", "sub", "mul", "div"):
        a, b = apply_op(node[1], F), apply_op(node[2], F)
        if kind == "add": return a + b
        if kind == "sub": return a - b
        if kind == "mul": return a * b
        return _safe_div(a, b)
    raise ValueError(f"unknown op {kind}")

def expr_str(node):
    k = node[0]
    if k == "field": return node[1]
    if k in ("ts_mean", "ts_std", "delta", "delay", "ts_zscore"):
        return f"{k}({expr_str(node[1])},{node[2]})"
    if k in ("cs_rank", "cs_zscore"):
        return f"{k}({expr_str(node[1])})"
    return f"{k}({expr_str(node[1])},{expr_str(node[2])})"

# --------------------------------------------------------------------------- #
# 3. RANDOM EXPRESSION GENERATION + MUTATION (the L3 search)
# --------------------------------------------------------------------------- #

TS_UNARY = ["ts_mean", "ts_std", "delta", "delay", "ts_zscore"]
CS_UNARY = ["cs_rank", "cs_zscore"]
BINARY   = ["add", "sub", "mul", "div"]

def rand_expr(depth):
    if depth <= 0 or rng.random() < 0.25:
        return ("field", str(rng.choice(FIELDS)))
    r = rng.random()
    if r < 0.45:
        return (str(rng.choice(TS_UNARY)), rand_expr(depth - 1), int(rng.choice(WINDOWS)))
    if r < 0.70:
        return (str(rng.choice(CS_UNARY)), rand_expr(depth - 1))
    return (str(rng.choice(BINARY)), rand_expr(depth - 1), rand_expr(depth - 1))

def mutate(node, depth=3):
    if rng.random() < 0.3:
        return rand_expr(depth)
    k = node[0]
    if k == "field":
        return ("field", str(rng.choice(FIELDS)))
    if k in ("ts_mean", "ts_std", "delta", "delay", "ts_zscore"):
        if rng.random() < 0.5:
            return (k, mutate(node[1], depth - 1), int(rng.choice(WINDOWS)))
        return (k, node[1], int(rng.choice(WINDOWS)))
    if k in ("cs_rank", "cs_zscore"):
        return (k, mutate(node[1], depth - 1))
    return (k, mutate(node[1], depth - 1), mutate(node[2], depth - 1))

# --------------------------------------------------------------------------- #
# 4. THE COST-FIRST GATE — score a signal via a real net long/short portfolio
# --------------------------------------------------------------------------- #

def score_signal(sig, rebal=1, ls_pct=0.20):
    """Score a signal by a REAL long/short book that rebalances every `rebal` days (holds between).
    P&L uses daily returns (DAILY_RET); IC/sign use the candidate's own N-day horizon. Module globals."""
    sig = sig.replace([np.inf, -np.inf], np.nan)
    valid = sig.notna().sum(axis=1) >= 8
    sig = sig[valid]
    if len(sig) < 300:
        return None

    fwdv = (CLOSE.shift(-rebal) / CLOSE - 1.0).reindex(sig.index)   # candidate's own horizon
    ic = sig.rank(axis=1).corrwith(fwdv.rank(axis=1), axis=1).dropna()
    if len(ic) < 250 or ic.std() == 0:
        return None
    ic_mean = ic.mean()
    n_reb = max(1, len(ic) // rebal)                 # independent rebalances (for IC t-stat)
    ic_t = ic_mean / ic.std() * np.sqrt(n_reb)
    sign = 1.0 if ic_mean >= 0 else -1.0

    # target weights each day, dollar-neutral equal-weight top/bottom ls_pct
    r = (sign * sig).rank(axis=1, pct=True)
    long_, short = (r >= 1 - ls_pct).astype(float), (r <= ls_pct).astype(float)
    tw = long_.div(long_.sum(axis=1).replace(0, np.nan), axis=0) \
         - short.div(short.sum(axis=1).replace(0, np.nan), axis=0)
    tw = tw.fillna(0.0)

    # rebalance only every `rebal` days: hold weights in between -> turnover drops ~1/rebal
    if rebal > 1:
        hold = (np.arange(len(tw)) % rebal) != 0
        w = tw.mask(pd.Series(hold, index=tw.index), axis=0).ffill().fillna(0.0)
    else:
        w = tw

    daily = DAILY_RET.reindex(sig.index)
    gross = (w * daily).sum(axis=1)                  # daily P&L of the held book
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)  # nonzero only on rebalance days
    gross_expo = w.abs().sum(axis=1)

    spread = CFG["roundtrip_spread_bp"] / 1e4
    swap_daily = (CFG["swap_annual_pct"] / 100.0) / TRADING_DAYS
    cost = turnover * spread + gross_expo * swap_daily
    net = gross - cost

    net_sharpe = float(net.mean() / net.std() * np.sqrt(TRADING_DAYS)) if net.std() > 0 else 0.0
    gross_sharpe = float(gross.mean() / gross.std() * np.sqrt(TRADING_DAYS)) if gross.std() > 0 else 0.0
    daily_edge, daily_cost = gross.mean(), cost.mean()
    edge_cost_ratio = daily_edge / daily_cost if daily_cost > 0 else np.inf

    passed = (net_sharpe >= CFG["min_net_sharpe"]
              and abs(ic_t) >= CFG["min_ic_t"]
              and net.mean() > 0
              and edge_cost_ratio >= CFG["min_edge_cost_ratio"])

    return {
        "net_sharpe": round(net_sharpe, 3),
        "gross_sharpe": round(gross_sharpe, 3),
        "ic_mean": round(float(ic_mean), 4),
        "ic_t": round(float(ic_t), 2),
        "ann_net_ret_pct": round(float(net.mean() * TRADING_DAYS * 100), 2),
        "turnover": round(float(turnover.mean()), 3),
        "edge_cost_ratio": round(float(edge_cost_ratio), 2),
        "rebal_days": int(rebal),
        "ls_pct": round(float(ls_pct), 2),
        "sign": int(sign),
        "n_days": int(len(ic)),
        "passed": bool(passed),
        "_sig": sig,
    }

# --- genome = formula + execution knobs (horizon + concentration), all searched together ---
def rand_genome():
    return {"expr": rand_expr(3),
            "rebal": int(rng.choice(REBAL_CHOICES)),
            "ls": float(rng.choice(LS_CHOICES))}

def mutate_genome(g):
    h = dict(g)
    roll = rng.random()
    if roll < 0.6:
        h["expr"] = mutate(g["expr"])          # change the formula
    elif roll < 0.8:
        h["rebal"] = int(rng.choice(REBAL_CHOICES))   # change the holding horizon
    else:
        h["ls"] = float(rng.choice(LS_CHOICES))       # change book concentration
    return h

def genome_key(g):
    return f"{expr_str(g['expr'])}|r{g['rebal']}|ls{g['ls']}"

def evaluate(g, F):
    try:
        sig = apply_op(g["expr"], F)
        if not isinstance(sig, pd.DataFrame):
            return None
        return score_signal(sig, g["rebal"], g["ls"])
    except Exception:
        return None

# --------------------------------------------------------------------------- #
# 5. GENETIC SEARCH
# --------------------------------------------------------------------------- #

def genetic_search(F):
    pop = [rand_genome() for _ in range(POP)]
    hall = {}
    for gen in range(GENERATIONS):
        scored = []
        for g in pop:
            m = evaluate(g, F)
            if m is None:
                continue
            key = genome_key(g)
            scored.append((m["net_sharpe"], key, m, g))
            if m["passed"] and (key not in hall or m["net_sharpe"] > hall[key][0]["net_sharpe"]):
                hall[key] = (m, g)
        scored.sort(key=lambda x: x[0], reverse=True)
        elite = [s[3] for s in scored[:max(10, POP // 10)]]
        best = scored[0][0] if scored else float("nan")
        r_at_best = f"r{scored[0][3]['rebal']}" if scored else "-"
        print(f"  gen {gen:2d}: evaluated {len(scored):4d}  passing_total {len(hall):3d}  "
              f"best_net_sharpe {best:.2f} ({r_at_best})")
        if not elite:
            elite = [rand_genome() for _ in range(10)]
        nxt = list(elite)
        while len(nxt) < POP:
            roll = rng.random()
            if roll < 0.6:
                nxt.append(mutate_genome(elite[rng.integers(len(elite))]))
            elif roll < 0.85 and len(elite) >= 2:
                a, b = elite[rng.integers(len(elite))], elite[rng.integers(len(elite))]
                nxt.append({"expr": (str(rng.choice(BINARY)), a["expr"], b["expr"]),
                            "rebal": int(rng.choice([a["rebal"], b["rebal"]])),
                            "ls": float(rng.choice([a["ls"], b["ls"]]))})
            else:
                nxt.append(rand_genome())
        pop = nxt
    return hall

# --------------------------------------------------------------------------- #
# 6. LLM HYPOTHESIS STAGE (second producer -> same gate). Off by default.
# --------------------------------------------------------------------------- #

def parse_expr(s):
    import re
    toks = re.findall(r"[A-Za-z_]+|\d+|[(),]", s.strip())
    pos = 0
    def parse():
        nonlocal pos
        t = toks[pos]; pos += 1
        if t in FIELDS:
            return ("field", t)
        if pos < len(toks) and toks[pos] == "(":
            pos += 1
            args = [parse()]
            while toks[pos] == ",":
                pos += 1
                if toks[pos].isdigit():
                    args.append(int(toks[pos])); pos += 1
                else:
                    args.append(parse())
            pos += 1
            return tuple([t] + args)
        raise ValueError
    try:
        node = parse()
        return node if isinstance(node, tuple) else None
    except Exception:
        return None

def llm_stage(F, n=40):
    """Ask a local Ollama model (localhost, in-notebook) for expressions in our grammar."""
    import requests
    grammar = ("Fields: close,ret1,vol,dolvol,hl_range,oc_ret,gap. "
               "Ops: ts_mean(x,w) ts_std(x,w) delta(x,w) delay(x,w) ts_zscore(x,w) "
               "cs_rank(x) cs_zscore(x) add(x,y) sub(x,y) mul(x,y) div(x,y). windows w in 2,3,5,10,20,40. "
               "Wrap the final expression in cs_rank(...) or cs_zscore(...).")
    prompt = ("You are a quant proposing cross-sectional equity alpha factors with economic rationale. "
              f"Grammar: {grammar} Return ONLY a JSON list of {n} objects "
              '[{"why":"...","expr":"cs_rank(...)"}].')
    model = os.environ.get("QMINER_LLM_MODEL", "gemma4:e4b-json")
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": model, "prompt": prompt, "stream": False,
                                "format": "json", "options": {"temperature": 0.9}}, timeout=600)
        items = json.loads(r.json()["response"])
        items = items if isinstance(items, list) else items.get("factors", items.get("items", []))
    except Exception as e:
        print(f"  LLM stage skipped: {e}")
        return {}
    hall = {}
    for it in items:
        node = parse_expr(it.get("expr", ""))
        if node is None:
            continue
        g = {"expr": node, "rebal": REBAL, "ls": CFG["long_short_pct"]}
        m = evaluate(g, F)
        if m and m["passed"]:
            m["_why"] = it.get("why", "")
            hall[genome_key(g)] = (m, g)
    print(f"  LLM produced {len(hall)} passing candidates")
    return hall

# --------------------------------------------------------------------------- #
# 7. DEDUP + OUTPUT
# --------------------------------------------------------------------------- #

def dedup_and_save(hall):
    ranked = sorted(hall.values(), key=lambda mv: mv[0]["net_sharpe"], reverse=True)
    kept = []
    for m, g in ranked:
        sig_stack = m["_sig"].stack()
        if any(pd.notna(c) and abs(c) > DEDUP_IC
               for c in [sig_stack.corr(km["_sig"].stack()) for km, _ in kept]):
            continue
        kept.append((m, g))

    rows = []
    for m, g in kept:
        row = {k: v for k, v in m.items() if not k.startswith("_")}
        row["expr"] = expr_str(g["expr"])
        row["why"] = m.get("_why", "")
        rows.append(row)
    cols = ["expr", "net_sharpe", "gross_sharpe", "ann_net_ret_pct", "ic_mean", "ic_t",
            "turnover", "edge_cost_ratio", "rebal_days", "ls_pct", "sign", "n_days", "why"]
    df = pd.DataFrame(rows, columns=cols)   # keeps header even when empty (no read_csv crash)
    csv_path = os.path.join(OUT_DIR, f"candidates_{MODE}.csv")
    df.to_csv(csv_path, index=False)
    df.to_json(os.path.join(OUT_DIR, f"candidates_{MODE}.json"), orient="records", indent=2)
    return df, csv_path

# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #

def main():
    global DAILY_RET, CLOSE
    print(f"=== qminer  mode={MODE}  swap_dodge={CFG['swap_annual_pct']==0}  "
          f"pop={POP}  gens={GENERATIONS}  use_llm={USE_LLM} ===")
    print(f"Searching: formula + horizon {REBAL_CHOICES}d + concentration {LS_CHOICES} per candidate")
    print(f"Universe: {len(CFG['universe'])} symbols | cost: {CFG['roundtrip_spread_bp']}bp rt + "
          f"{CFG['swap_annual_pct']}%/yr swap | gate: net_sharpe>={CFG['min_net_sharpe']}, "
          f"ic_t>={CFG['min_ic_t']}, edge/cost>={CFG['min_edge_cost_ratio']}")
    print("Loading data...")
    F, close, universe = load_panel(CFG["universe"], START)
    CLOSE = close
    DAILY_RET = close.shift(-1) / close - 1.0        # position at t earns t->t+1 (no look-ahead)
    print(f"  loaded {len(universe)} tickers, {len(close)} days "
          f"({close.index[0].date()} -> {close.index[-1].date()})")

    print("Brute-force genetic search...")
    hall = genetic_search(F)
    if USE_LLM:
        print("LLM hypothesis stage...")
        hall.update(llm_stage(F))

    print(f"Dedup ({len(hall)} raw passers) + save...")
    df, path = dedup_and_save(hall)
    print(f"\n{len(df)} deduped candidates -> {path}")
    if len(df):
        print(df.head(15).to_string(index=False))
    else:
        print("No candidate cleared the cost gate. (Expected often — that's the gate working.)")


if __name__ == "__main__":
    main()
