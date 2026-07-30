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

## RL track — `alphagen_ftmo/` (AlphaGen adapter)

A second producer feeding the same cost-first gate, using **reinforcement learning** instead of
genetic search. Built on [AlphaGen](https://github.com/RL-MLDM/alphagen) (RL-MLDM), which frames
alpha discovery as the sequential construction of symbolic expressions and trains a PPO policy
over the operator/operand token space.

What was changed for this project:

- **`data.py` — data seam.** Replaced AlphaGen's fixed `StockData` source with an adapter serving
  either yfinance bars or locally cached data, so the policy can train against the same FTMO
  universe the genetic track uses.
- **`reward.py` — cost-aware reward.** The stock reward is the information coefficient between the
  generated alpha and forward returns. Raw IC rewards signals that flip every bar, and that
  turnover costs more in spread + swap than the signal earns. The reward here is therefore
  **IC net of a turnover penalty**, carrying the same real MT5 cost model as the gate, so the
  policy optimises for edge that survives execution rather than for correlation.
- **`profiles.py` / `universe_pick.py` — universe selection**, so training runs on a coherent
  cross-section rather than an arbitrary basket.
- **`_pool_ic.py`, `_ensemble_subset.py`, `_train_select.py`** — selection layer: pooled-IC scoring
  across the universe plus ensemble-subset search over survivors, so a candidate has to hold up
  broadly rather than on a single instrument.

**Run:** `python push_ag.py` builds `alphagen_kaggle.ipynb` and dispatches it to Kaggle.
Longest completed run: **200k steps on a Tesla T4**. Results land in `results_ag/` (gitignored).

**Honest status.** Candidates that score well in-sample largely do not survive out-of-sample — the
expected outcome in a low signal-to-noise, non-stationary domain where the environment cannot be
re-run, which makes this effectively offline RL against a fixed history. Mitigations in place:
splitting by time rather than at random, penalising turnover and concentration in the reward
itself, and scoring pooled across the universe. Treated as a candidate generator feeding a manual
stress-test gate, not as an oracle.

## Status / TODO
- [x] engine + gate (synthetic-validated), Kaggle notebook, push/pull driver, MT5 cost bridge
- [] real FTMO equity spread/swap (run `export_ftmo_costs.py` at US open — placeholder until then)
- [ ] overnight profile + swap-dodge timing (measure overnight vs cash-session spread → decides venue)
- [ ] LLM stage: align `QMINER_LLM_MODEL` with the ApplyPilot Ollama Modelfile
