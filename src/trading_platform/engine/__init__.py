"""Simulation engines: backtester, portfolio rotation, recurring options, walk-forward, and what-if."""

from .backtester import compare_strategies, run_backtest
from .metrics import compute_performance_metrics
from .optimizer import run_walk_forward_sweep
from .options_backtester import run_recurring_options_backtest
from .portfolio import run_portfolio_backtest
from .what_if import simulate_what_if_equity, simulate_what_if_options

__all__ = [
    "run_backtest",
    "compare_strategies",
    "compute_performance_metrics",
    "run_portfolio_backtest",
    "run_recurring_options_backtest",
    "run_walk_forward_sweep",
    "simulate_what_if_equity",
    "simulate_what_if_options",
]
