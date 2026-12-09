"""Simulation engines: historical backtester, multi-strategy comparator, and what-if replay."""

from .backtester import compare_strategies, run_backtest
from .metrics import compute_performance_metrics
from .what_if import simulate_what_if_equity, simulate_what_if_options

__all__ = [
    "run_backtest",
    "compare_strategies",
    "compute_performance_metrics",
    "simulate_what_if_equity",
    "simulate_what_if_options",
]
