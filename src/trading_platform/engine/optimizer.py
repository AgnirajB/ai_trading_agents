"""Walk-Forward Optimization & Parameter Sweep (In-Sample Train vs Out-of-Sample Test)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel

from trading_platform.data import get_data_provider
from trading_platform.models import PerformanceMetrics
from trading_platform.risk import RiskConfig

from .backtester import run_backtest

OptimizeMetric = Literal["sharpe_ratio", "total_return_pct", "sortino_ratio", "profit_factor"]


class SweepTrial(BaseModel):
    params: dict[str, Any]
    in_sample_metrics: PerformanceMetrics
    out_of_sample_metrics: PerformanceMetrics
    score: float


class WalkForwardResult(BaseModel):
    symbol: str
    strategy_id: str
    metric: OptimizeMetric
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, Any]
    best_in_sample: PerformanceMetrics
    best_out_of_sample: PerformanceMetrics
    overfitting_warning: str | None = None
    trials: list[SweepTrial]


def run_walk_forward_sweep(
    symbol: str,
    strategy_id: str,
    param_grid: dict[str, list[Any]],
    start_date: str,
    end_date: str,
    train_ratio: float = 0.70,
    initial_capital: float = 100_000.0,
    metric: OptimizeMetric = "sharpe_ratio",
    risk_config: RiskConfig | None = None,
    max_combinations: int = 36,
    bars: pd.DataFrame | None = None,
) -> WalkForwardResult:
    """Sweep parameter grid on In-Sample (train) window and validate on unseen Out-of-Sample (test) window."""
    if not (0.3 <= train_ratio <= 0.9):
        raise ValueError("train_ratio must be between 0.30 and 0.90.")

    if bars is None:
        df = get_data_provider().get_historical_bars(
            symbol=symbol, start_date=start_date, end_date=end_date, timeframe="1d"
        )
    else:
        df = bars.copy()

    if len(df) < 30:
        raise ValueError(f"Need at least 30 bars for walk-forward split (got {len(df)}).")

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    if len(train_df) < 15 or len(test_df) < 10:
        raise ValueError("Train or test split has too few bars; widen date range.")

    keys = list(param_grid.keys())
    value_lists = [param_grid[k] for k in keys]
    if any(len(vals) == 0 for vals in value_lists):
        raise ValueError("Parameter grid entries cannot be empty lists.")

    total_combos = math.prod(len(vals) for vals in value_lists) if value_lists else 1
    if total_combos > max_combinations:
        raise ValueError(
            f"Parameter grid has {total_combos} combinations (max allowed {max_combinations}). "
            "Reduce grid size."
        )
    combos = list(itertools.product(*value_lists)) if value_lists else [()]

    trials: list[SweepTrial] = []
    for combo in combos:
        params = dict(zip(keys, combo))
        # Guard invalid SMA windows (fast must be < slow)
        if "fast_window" in params and "slow_window" in params:
            if int(params["fast_window"]) >= int(params["slow_window"]):
                continue
        if "oversold" in params and "overbought" in params:
            if float(params["oversold"]) >= float(params["overbought"]):
                continue

        train_res = run_backtest(
            symbol=symbol,
            strategy=strategy_id,
            start_date=str(train_df.index[0].date()),
            end_date=str(train_df.index[-1].date()),
            initial_capital=initial_capital,
            risk_config=risk_config,
            strategy_params=params,
            bars=train_df,
        )
        test_res = run_backtest(
            symbol=symbol,
            strategy=strategy_id,
            start_date=str(test_df.index[0].date()),
            end_date=str(test_df.index[-1].date()),
            initial_capital=initial_capital,
            risk_config=risk_config,
            strategy_params=params,
            bars=test_df,
        )
        score = float(getattr(train_res.metrics, metric))
        trials.append(
            SweepTrial(
                params=params,
                in_sample_metrics=train_res.metrics,
                out_of_sample_metrics=test_res.metrics,
                score=round(score, 4),
            )
        )

    if not trials:
        raise ValueError("No valid parameter combinations remained after constraint filtering.")

    trials.sort(key=lambda t: t.score, reverse=True)
    best = trials[0]

    warning: str | None = None
    in_ret = best.in_sample_metrics.total_return_pct
    out_ret = best.out_of_sample_metrics.total_return_pct
    if in_ret > 5.0 and out_ret < 0.0:
        warning = (
            f"Potential Overfitting Detected: In-sample return was {in_ret:+.2f}%, "
            f"but out-of-sample return dropped to {out_ret:+.2f}%."
        )

    return WalkForwardResult(
        symbol=symbol.upper(),
        strategy_id=strategy_id,
        metric=metric,
        train_start=str(train_df.index[0].date()),
        train_end=str(train_df.index[-1].date()),
        test_start=str(test_df.index[0].date()),
        test_end=str(test_df.index[-1].date()),
        best_params=best.params,
        best_in_sample=best.in_sample_metrics,
        best_out_of_sample=best.out_of_sample_metrics,
        overfitting_warning=warning,
        trials=trials,
    )
