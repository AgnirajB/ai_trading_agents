"""Portfolio & trade performance analytics (Sharpe, Sortino, CAGR, Drawdown, Profit Factor)."""

from __future__ import annotations

import math

import numpy as np

from trading_platform.models import EquityPoint, PerformanceMetrics, TradeRecord


_TIMEFRAME_PERIODS_PER_YEAR: dict[str, float] = {
    "1d": 252.0,
    "1wk": 52.0,
    "1mo": 12.0,
    "1h": 252.0 * 6.5,
    "30m": 252.0 * 13.0,
    "15m": 252.0 * 26.0,
    "5m": 252.0 * 78.0,
    "1m": 252.0 * 390.0,
}


def periods_per_year_for_timeframe(timeframe: str) -> float:
    """Return trading periods per year for annualizing CAGR, Sharpe, and Sortino."""
    return _TIMEFRAME_PERIODS_PER_YEAR.get(timeframe.strip().lower(), 252.0)


def compute_performance_metrics(
    initial_capital: float,
    equity_curve: list[EquityPoint],
    trades: list[TradeRecord],
    benchmark_return_pct: float | None = None,
    periods_per_year: float = 252.0,
) -> PerformanceMetrics:
    if not equity_curve:
        return PerformanceMetrics(
            initial_capital=initial_capital,
            final_equity=initial_capital,
            total_return_pct=0.0,
            cagr_pct=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown_pct=0.0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            total_trades=0,
            avg_trade_return_pct=0.0,
            benchmark_return_pct=benchmark_return_pct,
        )

    equities = np.array([pt.equity for pt in equity_curve], dtype=float)
    final_equity = float(equities[-1])
    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0 else 0.0

    ann_factor = periods_per_year if periods_per_year > 0 else 252.0
    n_periods = max(len(equities) - 1, 1)
    years = n_periods / ann_factor
    if years > 0 and initial_capital > 0:
        if final_equity > 0:
            cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
        else:
            cagr = -1.0
    else:
        cagr = 0.0

    period_returns = np.diff(equities) / np.where(equities[:-1] == 0, 1.0, equities[:-1])
    if len(period_returns) > 1 and np.std(period_returns) > 1e-12:
        sharpe = float((np.mean(period_returns) / np.std(period_returns)) * math.sqrt(ann_factor))
    else:
        sharpe = 0.0

    downside_dev = (
        float(np.sqrt(np.mean(np.minimum(period_returns, 0.0) ** 2)))
        if len(period_returns) > 1
        else 0.0
    )
    if downside_dev > 1e-12:
        sortino = float((np.mean(period_returns) / downside_dev) * math.sqrt(ann_factor))
    else:
        sortino = sharpe

    max_dd = max((pt.drawdown_pct for pt in equity_curve), default=0.0)

    closed_trades = [t for t in trades if t.exit_date is not None]
    total_trades = len(closed_trades)
    if total_trades > 0:
        wins = [t for t in closed_trades if t.pnl > 0]
        losses = [t for t in closed_trades if t.pnl < 0]
        win_rate = (len(wins) / total_trades) * 100.0
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = (
            round(gross_profit / gross_loss, 2)
            if gross_loss > 1e-9
            else (99.0 if gross_profit > 0 else 0.0)
        )
        avg_trade_ret = float(np.mean([t.return_pct for t in closed_trades]))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_ret = 0.0

    return PerformanceMetrics(
        initial_capital=round(initial_capital, 2),
        final_equity=round(final_equity, 2),
        total_return_pct=round(total_return * 100.0, 2),
        cagr_pct=round(cagr * 100.0, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        max_drawdown_pct=round(max_dd, 2),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 2),
        total_trades=total_trades,
        avg_trade_return_pct=round(avg_trade_ret, 2),
        benchmark_return_pct=round(benchmark_return_pct, 2)
        if benchmark_return_pct is not None
        else None,
    )
