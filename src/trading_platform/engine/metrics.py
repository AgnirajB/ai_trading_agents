"""Portfolio & trade performance analytics (Sharpe, Sortino, CAGR, Drawdown, Profit Factor)."""

from __future__ import annotations

import math

import numpy as np

from trading_platform.models import EquityPoint, PerformanceMetrics, TradeRecord


def compute_performance_metrics(
    initial_capital: float,
    equity_curve: list[EquityPoint],
    trades: list[TradeRecord],
    benchmark_return_pct: float | None = None,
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

    n_days = max(len(equities) - 1, 1)
    years = n_days / 252.0
    if years > 0 and final_equity > 0 and initial_capital > 0:
        cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    daily_returns = np.diff(equities) / np.where(equities[:-1] == 0, 1.0, equities[:-1])
    if len(daily_returns) > 1 and np.std(daily_returns) > 1e-12:
        sharpe = float((np.mean(daily_returns) / np.std(daily_returns)) * math.sqrt(252))
    else:
        sharpe = 0.0

    downside = daily_returns[daily_returns < 0]
    if len(downside) > 1 and np.std(downside) > 1e-12:
        sortino = float((np.mean(daily_returns) / np.std(downside)) * math.sqrt(252))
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
