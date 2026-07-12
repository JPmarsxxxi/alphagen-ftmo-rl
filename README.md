# qminer

Cost-gated cross-sectional alpha miner. Kaggle-native, mode-aware. Feeds candidates to a
manual stress-test gate — it is a *volume/coverage* engine, not an oracle.

Companion to `finding-alphas` (which holds the alpha log + validated backtest engine).
qminer stays self-contained; it copies in only what it needs (e.g. `data/ftmo_symbol_audit.csv`).

## The 4-layer stack
1. **Data** — yfinance daily bars for the profile's universe.
2. **Operators** — cross-sectional (`cs_rank`, `cs_zscore`) + time-series (`ts_mean`, `delta`, `delay`, …).
3. **Search** — genetic search over operator expressions (brute-force). LLM hypothesis stage is a
   second producer feeding the **same** gate (in-notebook Ollama on localhost).
4. **Gate — COST FIRST.** Every candidate scored by a real long/short portfolio sim net of
   spread + swap. Nothing is "good" gross-only. Dedup by pairwise signal IC (>0.7 dropped).

## Modes (profiles differ only in universe + cost + rebalance)
- `ftmo` — 59 FTMO equity CFDs, real MT5 spread/swap, daily rebalance, strict gate. **Priority.**
- `owncapital` — broad universe, cheaper real-broker costs, looser gate.

## Workflow
```
python build_notebook.py         # regen qminer_kaggle.ipynb from qminer.py (source of truth)
python push_miner.py             # push to Kaggle, run brute-force batch, pull results/candidates_ftmo.csv
python push_miner.py --gpu       # enable T4 for the in-notebook LLM stage
python export_ftmo_costs.py      # MT5 -> data/ftmo_costs.json (run during US session; overrides placeholder costs)
```
Review `results/candidates_ftmo.csv`, then stress-test survivors in `finding-alphas`.

## Status / TODO
- [x] engine + gate (synthetic-validated), Kaggle notebook, push/pull driver, MT5 cost bridge
- [] real FTMO equity spread/swap (run `export_ftmo_costs.py` at US open — placeholder until then)
- [ ] overnight profile + swap-dodge timing (measure overnight vs cash-session spread → decides venue)
- [ ] LLM stage: align `QMINER_LLM_MODEL` with the ApplyPilot Ollama Modelfile
