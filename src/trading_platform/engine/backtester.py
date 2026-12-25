"""Event-driven historical strategy backtester & multi-strategy comparator."""

from __future__ import annotations

from typing import Any

import pandas as pd

from trading_platform.config import get_settings
from trading_platform.data import get_data_provider
from trading_platform.indicators import compute_indicators
from trading_platform.models import (
    AssetType,
    BacktestResult,
    EquityPoint,
    SignalAction,
    TradeRecord,
)
from trading_platform.risk import RiskConfig, RiskManager
from trading_platform.strategies import BaseStrategy, create_strategy

from .metrics import compute_performance_metrics, periods_per_year_for_timeframe


def _format_bar_ts(ts: pd.Timestamp, is_intraday: bool) -> str:
    return ts.isoformat(timespec="minutes") if is_intraday else str(ts.date())


def run_backtest(
    symbol: str,
    strategy: str | BaseStrategy,
    start_date: str,
    end_date: str,
    initial_capital: float = 100_000.0,
    timeframe: str = "1d",
    risk_config: RiskConfig | None = None,
    slippage_bps: float | None = None,
    commission_per_share: float | None = None,
    strategy_params: dict[str, Any] | None = None,
    bars: pd.DataFrame | None = None,
) -> BacktestResult:
    """Run a look-ahead-free historical paper simulation for a strategy over [start_date, end_date]."""
    settings = get_settings()
    strat = (
        create_strategy(strategy, **(strategy_params or {}))
        if isinstance(strategy, str)
        else strategy
    )
    rm = RiskManager(risk_config)
    if strat.name == "buy_and_hold":
        # Buy & Hold is a benchmark baseline and should not be artificially capped at 25%
        rm = RiskManager(
            RiskConfig(
                max_position_pct=0.98,
                max_portfolio_drawdown_pct=1.0,
                default_stop_loss_pct=0.0,
                default_take_profit_pct=0.0,
                min_confidence=0.0,
            )
        )
    slip_rate = (
        slippage_bps if slippage_bps is not None else settings.default_slippage_bps
    ) / 10_000.0
    comm_per_share = (
        commission_per_share
        if commission_per_share is not None
        else settings.default_commission_per_share
    )

    if bars is None:
        provider = get_data_provider()
        raw_bars = provider.get_historical_bars(
            symbol=symbol, start_date=start_date, end_date=end_date, timeframe=timeframe
        )
    else:
        raw_bars = bars.copy()

    df = compute_indicators(raw_bars)
    if len(df) < 2:
        raise ValueError(f"Insufficient bars ({len(df)}) to backtest {symbol}.")

    is_intraday = timeframe.strip().lower() not in ("1d", "1wk", "1mo")

    cash = float(initial_capital)
    shares = 0
    entry_price = 0.0
    entry_fees = 0.0
    entry_date = ""
    entry_reason = ""
    active_sl: float | None = None
    active_tp: float | None = None
    peak_equity = float(initial_capital)
    breaker_tripped = False

    first_close = float(df["close"].iloc[0])
    equity_curve: list[EquityPoint] = []
    trades: list[TradeRecord] = []
    notes: list[str] = []

    for idx in range(len(df)):
        window = df.iloc[: idx + 1]
        bar = window.iloc[-1]
        bar_date = _format_bar_ts(window.index[-1], is_intraday)
        close = float(bar["close"])
        exited_this_bar = False

        # 1. Check deterministic stop-loss / take-profit on open position
        if shares > 0:
            trigger_reason = rm.evaluate_exit_triggers(
                entry_price=entry_price,
                current_price=close,
                side="LONG",
                stop_loss_pct=active_sl,
                take_profit_pct=active_tp,
            )
            if trigger_reason:
                fill_price = close * (1.0 - slip_rate)
                exit_fees = shares * comm_per_share
                total_fees = entry_fees + exit_fees
                proceeds = shares * fill_price - exit_fees
                pnl = (fill_price - entry_price) * shares - total_fees
                cost_basis = entry_price * shares + entry_fees
                ret_pct = (pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
                cash += proceeds
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=bar_date,
                        symbol=symbol.upper(),
                        asset_type=AssetType.EQUITY,
                        side="LONG",
                        quantity=float(shares),
                        entry_price=round(entry_price, 4),
                        exit_price=round(fill_price, 4),
                        pnl=round(pnl, 2),
                        return_pct=round(ret_pct, 2),
                        fees=round(total_fees, 2),
                        reason=trigger_reason,
                    )
                )
                shares = 0
                entry_fees = 0.0
                exited_this_bar = True

        # 2. Evaluate drawdown circuit breaker
        current_equity = cash + shares * close
        peak_equity = max(peak_equity, current_equity)
        if not breaker_tripped and rm.check_drawdown_breaker(current_equity, peak_equity):
            breaker_tripped = True
            notes.append(
                f"Drawdown circuit breaker tripped on {bar_date} "
                f"(max allowed {rm.config.max_portfolio_drawdown_pct * 100:.1f}%)."
            )
            if shares > 0:
                fill_price = close * (1.0 - slip_rate)
                exit_fees = shares * comm_per_share
                total_fees = entry_fees + exit_fees
                pnl = (fill_price - entry_price) * shares - total_fees
                cost_basis = entry_price * shares + entry_fees
                ret_pct = (pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
                cash += shares * fill_price - exit_fees
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=bar_date,
                        symbol=symbol.upper(),
                        asset_type=AssetType.EQUITY,
                        side="LONG",
                        quantity=float(shares),
                        entry_price=round(entry_price, 4),
                        exit_price=round(fill_price, 4),
                        pnl=round(pnl, 2),
                        return_pct=round(ret_pct, 2),
                        fees=round(total_fees, 2),
                        reason="Portfolio Drawdown Circuit Breaker",
                    )
                )
                shares = 0
                entry_fees = 0.0
                exited_this_bar = True

        # 3. Ask strategy for signal (strictly using bars up to current bar)
        if not breaker_tripped and not exited_this_bar:
            signal = strat.generate_signal(
                symbol=symbol.upper(), history=window, has_position=(shares > 0)
            )
            if signal.action == SignalAction.BUY and shares == 0:
                fill_price = close * (1.0 + slip_rate)
                qty = rm.compute_position_size(
                    portfolio_equity=current_equity,
                    available_cash=cash,
                    price=fill_price,
                    requested_weight=signal.target_weight,
                    confidence=signal.confidence,
                )
                if qty > 0:
                    fees = qty * comm_per_share
                    cost = qty * fill_price + fees
                    if cost <= cash:
                        cash -= cost
                        shares = qty
                        entry_price = fill_price
                        entry_fees = fees
                        entry_date = bar_date
                        entry_reason = signal.reason
                        active_sl = signal.stop_loss_pct
                        active_tp = signal.take_profit_pct

            elif signal.action == SignalAction.SELL and shares > 0:
                fill_price = close * (1.0 - slip_rate)
                exit_fees = shares * comm_per_share
                total_fees = entry_fees + exit_fees
                pnl = (fill_price - entry_price) * shares - total_fees
                cost_basis = entry_price * shares + entry_fees
                ret_pct = (pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
                cash += shares * fill_price - exit_fees
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=bar_date,
                        symbol=symbol.upper(),
                        asset_type=AssetType.EQUITY,
                        side="LONG",
                        quantity=float(shares),
                        entry_price=round(entry_price, 4),
                        exit_price=round(fill_price, 4),
                        pnl=round(pnl, 2),
                        return_pct=round(ret_pct, 2),
                        fees=round(total_fees, 2),
                        reason=signal.reason or entry_reason,
                    )
                )
                shares = 0
                entry_fees = 0.0

        # 4. Record end-of-bar equity point
        pos_val = shares * close
        equity = cash + pos_val
        peak_equity = max(peak_equity, equity)
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        bench_eq = initial_capital * (close / first_close)
        equity_curve.append(
            EquityPoint(
                date=bar_date,
                equity=round(equity, 2),
                cash=round(cash, 2),
                position_value=round(pos_val, 2),
                drawdown_pct=round(dd_pct, 2),
                benchmark_equity=round(bench_eq, 2),
            )
        )

    # Mark open position at final bar for trade ledger transparency
    if shares > 0:
        final_close = float(df["close"].iloc[-1])
        final_date = _format_bar_ts(df.index[-1], is_intraday)
        unrealized_pnl = (final_close - entry_price) * shares - entry_fees
        cost_basis = entry_price * shares + entry_fees
        unrealized_ret = (unrealized_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
        trades.append(
            TradeRecord(
                entry_date=entry_date,
                exit_date=final_date,
                symbol=symbol.upper(),
                asset_type=AssetType.EQUITY,
                side="LONG",
                quantity=float(shares),
                entry_price=round(entry_price, 4),
                exit_price=round(final_close, 4),
                pnl=round(unrealized_pnl, 2),
                return_pct=round(unrealized_ret, 2),
                fees=round(entry_fees, 2),
                reason="Mark-to-Market End of Simulation",
            )
        )

    benchmark_return_pct = ((float(df["close"].iloc[-1]) / first_close) - 1.0) * 100.0
    metrics = compute_performance_metrics(
        initial_capital=initial_capital,
        equity_curve=equity_curve,
        trades=trades,
        benchmark_return_pct=benchmark_return_pct,
        periods_per_year=periods_per_year_for_timeframe(timeframe),
    )

    return BacktestResult(
        strategy_name=strat.name,
        symbol=symbol.upper(),
        start_date=str(df.index[0].date()),
        end_date=str(df.index[-1].date()),
        timeframe=timeframe,
        metrics=metrics,
        equity_curve=equity_curve,
        trades=trades,
        parameters=strat.params,
        notes=notes,
    )


def compare_strategies(
    symbol: str,
    strategy_ids: list[str],
    start_date: str,
    end_date: str,
    initial_capital: float = 100_000.0,
    timeframe: str = "1d",
    risk_config: RiskConfig | None = None,
) -> list[BacktestResult]:
    """Fetch market data once and compare multiple strategies over the exact same interval."""
    provider = get_data_provider()
    shared_bars = provider.get_historical_bars(
        symbol=symbol, start_date=start_date, end_date=end_date, timeframe=timeframe
    )
    results: list[BacktestResult] = []
    for sid in strategy_ids:
        res = run_backtest(
            symbol=symbol,
            strategy=sid,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            timeframe=timeframe,
            risk_config=risk_config,
            bars=shared_bars,
        )
        results.append(res)
    return results
