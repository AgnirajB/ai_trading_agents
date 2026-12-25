"""Recurring Options Strategy Backtester (Wheel, Covered Call, Iron Condor, CSP, Spreads)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

from trading_platform.data import get_data_provider
from trading_platform.models import (
    AssetType,
    BacktestResult,
    EquityPoint,
    OptionLegSpec,
    OptionSide,
    OptionType,
    TradeRecord,
)
from trading_platform.options import (
    build_option_structure,
    estimate_realized_volatility,
    price_option_legs,
)
from trading_platform.options.structures import compute_option_capital_at_risk

from .metrics import compute_performance_metrics

RecurringOptionStrategy = Literal[
    "wheel",
    "covered_call",
    "iron_condor",
    "cash_secured_put",
    "bull_call_spread",
]


def _round_strike(price: float) -> float:
    if price < 25:
        step = 0.5
    elif price < 200:
        step = 1.0
    else:
        step = 5.0
    return max(0.5, round(price / step) * step)


def run_recurring_options_backtest(
    symbol: str,
    strategy_type: RecurringOptionStrategy = "iron_condor",
    start_date: str = "2024-01-01",
    end_date: str = "2025-01-01",
    initial_capital: float = 100_000.0,
    dte: int = 30,
    contracts: int = 1,
    width_pct: float = 0.05,
    profit_target_pct: float = 0.50,
    stop_loss_pct: float = 1.00,
    bars: pd.DataFrame | None = None,
) -> BacktestResult:
    """Backtest recurring rolling options strategies across a full historical window.

    Supports:
    - `iron_condor`: Sell 30-DTE OTM Iron Condors, take profit at 50% max credit, roll on exit/expiry.
    - `cash_secured_put`: Sell OTM Cash-Secured Puts repeatedly.
    - `bull_call_spread`: Buy ATM/OTM Bull Call Spreads repeatedly.
    - `covered_call`: Hold 100*contracts shares + sell OTM Calls every cycle.
    - `wheel`: Sell OTM Cash-Secured Put -> if assigned at expiry, hold shares & sell Covered Calls
      until called away -> repeat!
    """
    pre_entry_closes: pd.Series | None = None
    if bars is None:
        lookback_start = (
            datetime.fromisoformat(start_date) - timedelta(days=45)
        ).date().isoformat()
        full_df = get_data_provider().get_historical_bars(
            symbol=symbol, start_date=lookback_start, end_date=end_date, timeframe="1d"
        )
        start_ts = pd.Timestamp(start_date)
        if full_df.index.tz is not None and start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(full_df.index.tz)
        pre_entry_closes = full_df.loc[full_df.index < start_ts, "close"]
        df = full_df.loc[full_df.index >= start_ts].copy()
    else:
        df = bars.copy()

    if len(df) < 5:
        raise ValueError(f"Insufficient bars ({len(df)}) for recurring options backtest.")

    cash = float(initial_capital)
    shares_held = 0
    share_cost_basis = 0.0
    first_close = float(df["close"].iloc[0])

    # For covered_call, buy initial underlying shares on day 0
    if strategy_type == "covered_call":
        needed = 100 * contracts
        cost = needed * first_close
        if cost > cash:
            raise ValueError(
                f"Initial capital (${initial_capital:,.0f}) insufficient to buy {needed} shares of {symbol} at ${first_close:.2f}."
            )
        cash -= cost
        shares_held = needed
        share_cost_basis = first_close

    # Active option cycle state
    active_legs: list[OptionLegSpec] | None = None
    cycle_entry_ts: pd.Timestamp | None = None
    cycle_entry_date = ""
    cycle_initial_val = 0.0
    cycle_cap_risk = 1.0
    cycle_iv = 0.30
    cycle_label = ""

    peak_equity = float(initial_capital)
    equity_curve: list[EquityPoint] = []
    trades: list[TradeRecord] = []
    notes: list[str] = []

    def _current_iv(idx: int) -> float:
        past = (
            pd.concat([pre_entry_closes, df["close"].iloc[: idx + 1]])
            if pre_entry_closes is not None and not pre_entry_closes.empty
            else df["close"].iloc[: idx + 1]
        )
        return estimate_realized_volatility(past, window=20, fallback=0.28)

    for idx in range(len(df)):
        ts = df.index[idx]
        dt = str(ts.date())
        spot = float(df["close"].iloc[idx])
        iv_now = _current_iv(idx)

        # 1. Open new option cycle if none active
        if active_legs is None:
            cycle_iv = iv_now
            cycle_entry_ts = ts
            cycle_entry_date = dt

            if strategy_type == "iron_condor":
                cycle_label, active_legs = build_option_structure(
                    "iron_condor", spot, expiry_days=dte, contracts=contracts,
                    implied_volatility=cycle_iv, width_pct=width_pct,
                )
            elif strategy_type == "cash_secured_put":
                cycle_label, active_legs = build_option_structure(
                    "short_put", spot, expiry_days=dte, contracts=contracts,
                    implied_volatility=cycle_iv, width_pct=width_pct,
                )
            elif strategy_type == "bull_call_spread":
                cycle_label, active_legs = build_option_structure(
                    "bull_call_spread", spot, expiry_days=dte, contracts=contracts,
                    implied_volatility=cycle_iv, width_pct=width_pct,
                )
            elif strategy_type == "covered_call" or (strategy_type == "wheel" and shares_held >= 100 * contracts):
                strike = _round_strike(max(spot * (1.0 + width_pct), share_cost_basis))
                cycle_label = f"Covered Call ({strike}C, {dte} DTE)"
                active_legs = [
                    OptionLegSpec(
                        option_type=OptionType.CALL,
                        side=OptionSide.SHORT,
                        strike=strike,
                        expiry_days=dte,
                        contracts=contracts,
                        implied_volatility=cycle_iv,
                    )
                ]
            else:
                # Wheel phase 1: sell cash-secured OTM put
                cycle_label, active_legs = build_option_structure(
                    "short_put", spot, expiry_days=dte, contracts=contracts,
                    implied_volatility=cycle_iv, width_pct=width_pct,
                )
                cycle_label = f"Wheel CSP ({active_legs[0].strike}P, {dte} DTE)"

            entry_p = price_option_legs(active_legs, spot=spot, elapsed_days=0, default_iv=cycle_iv)
            cycle_initial_val = entry_p["value"]  # positive=debit, negative=credit
            cash -= cycle_initial_val  # debit reduces cash; credit (negative) adds cash
            cycle_cap_risk = compute_option_capital_at_risk(active_legs, cycle_initial_val, spot)

        # 2. Mark-to-market active cycle
        elapsed = int((ts - cycle_entry_ts).days) if cycle_entry_ts is not None else 0
        dte_rem = max(dte - elapsed, 0)
        mark = price_option_legs(
            active_legs, spot=spot, elapsed_days=elapsed, default_iv=iv_now, override_iv=iv_now
        )
        curr_opt_val = mark["value"]
        cycle_pnl = curr_opt_val - cycle_initial_val

        # Determine exit criteria (credit strategies take profit on % of credit collected)
        if cycle_initial_val < 0:
            max_credit = abs(cycle_initial_val)
            tp_hit = profit_target_pct > 0 and cycle_pnl >= max_credit * profit_target_pct
            sl_hit = stop_loss_pct > 0 and cycle_pnl <= -max_credit * stop_loss_pct
        else:
            tp_hit = profit_target_pct > 0 and cycle_pnl >= cycle_cap_risk * profit_target_pct
            sl_hit = stop_loss_pct > 0 and cycle_pnl <= -cycle_cap_risk * stop_loss_pct

        exit_reason: str | None = None
        if elapsed > 0:
            if dte_rem == 0:
                exit_reason = "Expiration (0 DTE)"
            elif tp_hit:
                exit_reason = f"Profit Target ({profit_target_pct * 100:.0f}%)"
            elif sl_hit:
                exit_reason = f"Stop-Loss ({stop_loss_pct * 100:.0f}%)"

        if exit_reason:
            # Close option legs at current mark
            cash += curr_opt_val
            ret_pct = (cycle_pnl / cycle_cap_risk) * 100.0 if cycle_cap_risk > 0 else 0.0

            # Handle Wheel / Covered Call assignment at expiration
            if dte_rem == 0 and len(active_legs) == 1:
                leg = active_legs[0]
                qty_shares = 100 * leg.contracts
                if (
                    strategy_type == "wheel"
                    and leg.option_type == OptionType.PUT
                    and leg.side == OptionSide.SHORT
                    and spot < leg.strike
                    and shares_held == 0
                ):
                    # Put assigned: buy shares at strike (option intrinsic already settled in cash)
                    cash += (leg.strike - spot) * qty_shares  # avoid double-counting intrinsic
                    cash -= leg.strike * qty_shares
                    shares_held = qty_shares
                    share_cost_basis = leg.strike
                    exit_reason = f"Wheel Put Assigned @ ${leg.strike:.2f}"
                    notes.append(f"{dt}: Assigned {qty_shares} shares of {symbol} at ${leg.strike:.2f}")
                elif (
                    strategy_type in ("wheel", "covered_call")
                    and leg.option_type == OptionType.CALL
                    and leg.side == OptionSide.SHORT
                    and spot > leg.strike
                    and shares_held >= qty_shares
                ):
                    # Shares called away at strike
                    cash += (spot - leg.strike) * qty_shares  # avoid double-counting intrinsic
                    cash += leg.strike * qty_shares
                    shares_held -= qty_shares
                    exit_reason = f"Shares Called Away @ ${leg.strike:.2f}"
                    notes.append(f"{dt}: Called away {qty_shares} shares of {symbol} at ${leg.strike:.2f}")
                    if strategy_type == "covered_call":
                        # Re-buy shares to continue covered call strategy
                        cash -= qty_shares * spot
                        shares_held = qty_shares
                        share_cost_basis = spot

            trades.append(
                TradeRecord(
                    entry_date=cycle_entry_date,
                    exit_date=dt,
                    symbol=symbol.upper(),
                    asset_type=AssetType.OPTION,
                    side="SHORT" if cycle_initial_val < 0 else "LONG",
                    quantity=float(contracts),
                    entry_price=round(abs(cycle_initial_val), 2),
                    exit_price=round(abs(curr_opt_val), 2),
                    pnl=round(cycle_pnl, 2),
                    return_pct=round(ret_pct, 2),
                    reason=f"{cycle_label} | {exit_reason}",
                )
            )
            active_legs = None
            curr_opt_val = 0.0

        # 3. Record equity curve point
        pos_val = shares_held * spot + curr_opt_val
        equity = cash + pos_val
        peak_equity = max(peak_equity, equity)
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        bench_eq = initial_capital * (spot / first_close)

        equity_curve.append(
            EquityPoint(
                date=dt,
                equity=round(equity, 2),
                cash=round(cash, 2),
                position_value=round(pos_val, 2),
                drawdown_pct=round(dd_pct, 2),
                benchmark_equity=round(bench_eq, 2),
            )
        )

    bench_ret = ((float(df["close"].iloc[-1]) / first_close) - 1.0) * 100.0
    metrics = compute_performance_metrics(
        initial_capital=initial_capital,
        equity_curve=equity_curve,
        trades=trades,
        benchmark_return_pct=bench_ret,
    )

    return BacktestResult(
        strategy_name=f"recurring_{strategy_type}",
        symbol=symbol.upper(),
        start_date=str(df.index[0].date()),
        end_date=str(df.index[-1].date()),
        timeframe="1d",
        metrics=metrics,
        equity_curve=equity_curve,
        trades=trades,
        parameters={
            "strategy_type": strategy_type,
            "dte": dte,
            "contracts": contracts,
            "width_pct": width_pct,
            "profit_target_pct": profit_target_pct,
            "stop_loss_pct": stop_loss_pct,
        },
        notes=notes,
    )
