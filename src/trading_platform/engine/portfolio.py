"""Portfolio-level multi-ticker backtesting, momentum rotation, and correlation analytics."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from trading_platform.data import get_data_provider
from trading_platform.models import EquityPoint, PerformanceMetrics, TradeRecord

from .metrics import compute_performance_metrics

PortfolioMode = Literal["momentum_rotation", "equal_weight", "inverse_volatility"]


class PortfolioBacktestResult(BaseModel):
    mode: PortfolioMode
    symbols: list[str]
    start_date: str
    end_date: str
    rebalance_every_n_days: int
    top_n: int
    metrics: PerformanceMetrics
    equity_curve: list[EquityPoint]
    correlation_matrix: dict[str, dict[str, float]]
    rebalance_history: list[dict[str, Any]] = Field(default_factory=list)
    final_weights: dict[str, float] = Field(default_factory=dict)


def run_portfolio_backtest(
    symbols: list[str],
    start_date: str,
    end_date: str,
    mode: PortfolioMode = "momentum_rotation",
    top_n: int = 2,
    rebalance_every_n_days: int = 21,
    lookback_days: int = 63,
    initial_capital: float = 100_000.0,
    slippage_bps: float = 5.0,
    bars_by_symbol: dict[str, pd.DataFrame] | None = None,
) -> PortfolioBacktestResult:
    """Backtest a multi-asset basket with periodic rebalancing and rotation rules."""
    clean_symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if len(clean_symbols) < 2:
        raise ValueError("Portfolio backtest requires at least 2 unique symbols.")

    if bars_by_symbol is None:
        provider = get_data_provider()
        price_map: dict[str, pd.Series] = {}
        for sym in clean_symbols:
            df = provider.get_historical_bars(sym, start_date, end_date, timeframe="1d")
            price_map[sym] = df["close"]
    else:
        price_map = {sym.strip().upper(): df["close"] for sym, df in bars_by_symbol.items() if sym.strip()}
        clean_symbols = list(price_map.keys())
        if len(clean_symbols) < 2:
            raise ValueError("Portfolio backtest requires at least 2 unique symbols.")

    prices = pd.DataFrame(price_map).dropna(how="any").sort_index()
    if len(prices) < 5:
        raise ValueError("Insufficient overlapping trading days across selected symbols.")

    returns_df = prices.pct_change().dropna()
    corr_raw = returns_df.corr().fillna(0.0)
    correlation_matrix = {
        sym: {other: round(float(corr_raw.loc[sym, other]), 3) for other in clean_symbols}
        for sym in clean_symbols
    }

    # Equal-weight buy-and-hold benchmark across the basket
    norm_prices = prices / prices.iloc[0]
    bench_series = norm_prices.mean(axis=1) * initial_capital

    cash = float(initial_capital)
    holdings: dict[str, float] = {sym: 0.0 for sym in clean_symbols}
    avg_cost: dict[str, float] = {sym: 0.0 for sym in clean_symbols}
    entry_dates: dict[str, str] = {}
    peak_equity = float(initial_capital)
    slip_rate = slippage_bps / 10_000.0
    effective_top_n = max(1, min(top_n, len(clean_symbols)))

    equity_curve: list[EquityPoint] = []
    rebalance_history: list[dict[str, Any]] = []
    trades: list[TradeRecord] = []
    current_weights: dict[str, float] = {sym: 0.0 for sym in clean_symbols}

    for idx in range(len(prices)):
        dt = str(prices.index[idx].date())
        row = prices.iloc[idx]

        # Rebalance on day 0 and every `rebalance_every_n_days` trading days
        if idx == 0 or (rebalance_every_n_days > 0 and idx % rebalance_every_n_days == 0):
            total_eq = cash + sum(holdings[s] * float(row[s]) for s in clean_symbols)
            target_weights: dict[str, float] = {s: 0.0 for s in clean_symbols}

            if mode == "equal_weight" or idx < min(lookback_days, 10):
                w = 1.0 / len(clean_symbols)
                target_weights = {s: w for s in clean_symbols}
            elif mode == "momentum_rotation":
                lb = min(idx, lookback_days)
                mom_scores = {
                    s: float((row[s] / prices[s].iloc[idx - lb]) - 1.0)
                    for s in clean_symbols
                }
                ranked = sorted(mom_scores.items(), key=lambda kv: kv[1], reverse=True)
                winners = [s for s, score in ranked[:effective_top_n] if score > -0.99]
                if not winners:
                    winners = [ranked[0][0]]
                w = 1.0 / len(winners)
                for s in winners:
                    target_weights[s] = w
            elif mode == "inverse_volatility":
                lb = min(idx, lookback_days)
                vols: dict[str, float] = {}
                for s in clean_symbols:
                    sub = prices[s].iloc[max(0, idx - lb) : idx + 1].pct_change().dropna()
                    v = float(sub.std()) if len(sub) >= 2 else 0.02
                    vols[s] = max(v, 1e-4)
                inv = {s: 1.0 / vols[s] for s in clean_symbols}
                inv_sum = sum(inv.values())
                target_weights = {s: inv[s] / inv_sum for s in clean_symbols}

            # Two-pass rebalance: execute all sells/trims first to free cash, then execute buys
            diffs: dict[str, float] = {}
            for s in clean_symbols:
                px = float(row[s])
                target_val = total_eq * target_weights[s]
                curr_val = holdings[s] * px
                diffs[s] = target_val - curr_val

            # Pass 1: Sells / trims
            for s in clean_symbols:
                diff_val = diffs[s]
                if diff_val >= -10.0 or holdings[s] <= 0:
                    continue
                px = float(row[s])
                sell_shares = min(holdings[s], abs(diff_val) / px)
                if sell_shares <= 0:
                    continue
                fill_px = px * (1.0 - slip_rate)
                cost_basis = avg_cost[s] if avg_cost[s] > 0 else px
                realized_pnl = (fill_px - cost_basis) * sell_shares
                ret_pct = ((fill_px - cost_basis) / cost_basis) * 100.0 if cost_basis > 0 else 0.0
                cash += sell_shares * fill_px
                holdings[s] -= sell_shares
                if holdings[s] <= 1e-9:
                    holdings[s] = 0.0
                    avg_cost[s] = 0.0
                trades.append(
                    TradeRecord(
                        entry_date=entry_dates.get(s, dt),
                        exit_date=dt,
                        symbol=s,
                        side="LONG",
                        quantity=round(sell_shares, 4),
                        entry_price=round(cost_basis, 4),
                        exit_price=round(fill_px, 4),
                        pnl=round(realized_pnl, 2),
                        return_pct=round(ret_pct, 2),
                        reason=f"Rebalance trim ({mode})",
                    )
                )

            # Pass 2: Buys using freed cash
            for s in clean_symbols:
                diff_val = diffs[s]
                if diff_val <= 10.0 or cash <= 0:
                    continue
                px = float(row[s])
                fill_px = px * (1.0 + slip_rate)
                spend = min(cash, diff_val)
                buy_shares = spend / fill_px if fill_px > 0 else 0.0
                if buy_shares <= 0:
                    continue
                prev_shares = holdings[s]
                new_total = prev_shares + buy_shares
                if prev_shares <= 0:
                    avg_cost[s] = fill_px
                    entry_dates[s] = dt
                else:
                    avg_cost[s] = ((prev_shares * avg_cost[s]) + (buy_shares * fill_px)) / new_total
                cash -= buy_shares * fill_px
                holdings[s] = new_total

            post_eq = cash + sum(holdings[s] * float(row[s]) for s in clean_symbols)
            current_weights = {
                s: round((holdings[s] * float(row[s])) / post_eq, 4) if post_eq > 0 else 0.0
                for s in clean_symbols
            }
            rebalance_history.append({"date": dt, "weights": current_weights})

        pos_val = sum(holdings[s] * float(row[s]) for s in clean_symbols)
        equity = cash + pos_val
        peak_equity = max(peak_equity, equity)
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        equity_curve.append(
            EquityPoint(
                date=dt,
                equity=round(equity, 2),
                cash=round(cash, 2),
                position_value=round(pos_val, 2),
                drawdown_pct=round(dd_pct, 2),
                benchmark_equity=round(float(bench_series.iloc[idx]), 2),
            )
        )

    bench_ret_pct = ((float(bench_series.iloc[-1]) / initial_capital) - 1.0) * 100.0
    metrics = compute_performance_metrics(
        initial_capital=initial_capital,
        equity_curve=equity_curve,
        trades=trades,
        benchmark_return_pct=bench_ret_pct,
    )

    return PortfolioBacktestResult(
        mode=mode,
        symbols=clean_symbols,
        start_date=str(prices.index[0].date()),
        end_date=str(prices.index[-1].date()),
        rebalance_every_n_days=rebalance_every_n_days,
        top_n=effective_top_n,
        metrics=metrics,
        equity_curve=equity_curve,
        correlation_matrix=correlation_matrix,
        rebalance_history=rebalance_history,
        final_weights=current_weights,
    )
