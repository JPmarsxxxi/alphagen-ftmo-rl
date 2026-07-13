"""
Cost-aware reward for AlphaGen — seam 2.

AlphaGen's reward is frictionless IC (correlation of the alpha/pool vs a target return).
That's the exact blind spot that kills FTMO strategies. We subclass its calculator and
subtract a TURNOVER cost from the IC, so the RL is pushed toward edges that survive spread+swap.

Design choice (first version): penalize IC rather than replace it with net-Sharpe.
  reward = IC  -  cost_lambda * turnover_cost
Minimally invasive: keeps IC as the core metric, so AlphaGen's LinearAlphaPool weight
optimization still works unchanged. `turnover` is the day-to-day L1 churn of the (per-day
normalized) alpha; `cost` applies the profile's spread + swap. cost_lambda maps cost->IC units.

A fuller version (replace IC with the ensemble's net long/short Sharpe) is the next iteration
once this runs end-to-end on Kaggle. Tested on Kaggle (needs torch + alphagen on sys.path).
"""
from typing import Optional, Sequence, Tuple
import torch
from torch import Tensor

from alphagen.data.expression import Expression
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import StockData


class CostAwareCalculator(QLibStockDataCalculator):
    def __init__(
        self,
        data: StockData,
        target: Optional[Expression] = None,
        roundtrip_spread_bp: float = 10.0,
        swap_annual_pct: float = 8.0,
        cost_lambda: float = 1.0,
        trading_days: int = 252,
    ):
        super().__init__(data, target)
        self.spread = roundtrip_spread_bp / 1e4
        self.swap_daily = (swap_annual_pct / 100.0) / trading_days
        self.cost_lambda = cost_lambda

    # ---- cost of holding/trading an alpha, in IC-equivalent units ----
    def _turnover_cost(self, value: Tensor) -> float:
        """value: (days, stocks), already normalized per day. Returns mean daily cost."""
        # dollar-neutral book weights ~ the normalized alpha; L1-normalize per day
        w = value / (value.abs().sum(dim=1, keepdim=True) + 1e-9)
        turnover = (w[1:] - w[:-1]).abs().sum(dim=1)          # per-day L1 churn
        gross_expo = w.abs().sum(dim=1)[1:]                   # ~1 (dollar-neutral)
        daily_cost = turnover * self.spread + gross_expo * self.swap_daily
        return daily_cost.mean().item()

    def _net(self, ic: float, value: Tensor) -> float:
        return ic - self.cost_lambda * self._turnover_cost(value)

    # ---- override the reward surface the RL/pool reads ----
    def calc_single_IC_ret(self, expr: Expression) -> float:
        value = self.evaluate_alpha(expr)
        return self._net(self._calc_IC(value, self.target), value)

    def calc_single_rIC_ret(self, expr: Expression) -> float:
        value = self.evaluate_alpha(expr)
        return self._net(self._calc_rIC(value, self.target), value)

    def calc_single_all_ret(self, expr: Expression) -> Tuple[float, float]:
        value = self.evaluate_alpha(expr)
        cost = self.cost_lambda * self._turnover_cost(value)
        return self._calc_IC(value, self.target) - cost, self._calc_rIC(value, self.target) - cost

    def calc_pool_IC_ret(self, exprs: Sequence[Expression], weights: Sequence[float]) -> float:
        with torch.no_grad():
            value = self.make_ensemble_alpha(exprs, weights)
            return self._net(self._calc_IC(value, self.target), value)

    def calc_pool_rIC_ret(self, exprs: Sequence[Expression], weights: Sequence[float]) -> float:
        with torch.no_grad():
            value = self.make_ensemble_alpha(exprs, weights)
            return self._net(self._calc_rIC(value, self.target), value)

    def calc_pool_all_ret(self, exprs: Sequence[Expression], weights: Sequence[float]) -> Tuple[float, float]:
        with torch.no_grad():
            value = self.make_ensemble_alpha(exprs, weights)
            cost = self.cost_lambda * self._turnover_cost(value)
            return self._calc_IC(value, self.target) - cost, self._calc_rIC(value, self.target) - cost
