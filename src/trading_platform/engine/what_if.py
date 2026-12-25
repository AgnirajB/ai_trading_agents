"""'What-If' Trade & Options Time-Interval Simulator.

Answers questions like:
- "What if I bought 100 shares of NVDA on 2025-06-01 with an 8% stop-loss and 25% take-profit?"
- "What if I opened an AAPL Bull Call Spread or Iron Condor on 2025-09-01 for 30 DTE?"
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from trading_platform.data import get_data_provider
from trading_platform.models import (
    OptionLegSpec,
    OptionTimelinePoint,
    WhatIfEquityResult,
    WhatIfOptionResult,
)
from trading_platform.options import (
    build_option_structure,
    estimate_realized_volatility,
    price_option_legs,
)
from trading_platform.options.structures import (
    OptionStructurePreset,
    compute_option_capital_at_risk,
)


def simulate_what_if_equity(
    symbol: str,
    start_date: str,
    end_date: str,
    shares: float = 100.0,
    side: str = "LONG",
    stop_loss_pct: float | None = 0.08,
    take_profit_pct: float | None = 0.25,
    bars: pd.DataFrame | None = None,
) -> WhatIfEquityResult:
    """Replay a single hypothetical equity trade over a historical date range."""
    if bars is None:
        df = get_data_provider().get_historical_bars(
            symbol=symbol, start_date=start_date, end_date=end_date, timeframe="1d"
        )
    else:
        df = bars.copy()

    if df.empty:
        raise ValueError(f"No data for {symbol} between {start_date} and {end_date}.")

    side_upper = side.strip().upper()
    if side_upper not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side '{side}'. Must be 'LONG' or 'SHORT'.")
    is_long = side_upper == "LONG"
    entry_price = float(df["close"].iloc[0])
    entry_date = str(df.index[0].date())
    initial_cost = abs(shares * entry_price)

    exit_price = entry_price
    exit_date = entry_date
    exit_reason = "Held to End of Interval"
    max_gain_pct = 0.0
    max_dd_pct = 0.0
    peak_val = initial_cost
    timeline: list[dict[str, Any]] = []

    for idx in range(len(df)):
        dt = str(df.index[idx].date())
        price = float(df["close"].iloc[idx])
        ret = (
            (price - entry_price) / entry_price
            if is_long
            else (entry_price - price) / entry_price
        )
        pnl = (price - entry_price) * shares if is_long else (entry_price - price) * shares
        val = initial_cost + pnl
        peak_val = max(peak_val, val)
        dd_pct = ((peak_val - val) / peak_val) * 100.0 if peak_val > 0 else 0.0
        max_gain_pct = max(max_gain_pct, ret * 100.0)
        max_dd_pct = max(max_dd_pct, dd_pct)

        timeline.append(
            {
                "date": dt,
                "price": round(price, 2),
                "position_value": round(val, 2),
                "unrealized_pnl": round(pnl, 2),
                "return_pct": round(ret * 100.0, 2),
            }
        )

        exit_price = price
        exit_date = dt
        if idx > 0:
            if stop_loss_pct and stop_loss_pct > 0 and ret <= -stop_loss_pct:
                exit_reason = f"Stop-Loss Triggered ({ret * 100:.2f}%)"
                break
            if take_profit_pct and take_profit_pct > 0 and ret >= take_profit_pct:
                exit_reason = f"Take-Profit Triggered (+{ret * 100:.2f}%)"
                break

    realized_pnl = (
        (exit_price - entry_price) * shares
        if is_long
        else (entry_price - exit_price) * shares
    )
    final_value = initial_cost + realized_pnl
    return_pct = (realized_pnl / initial_cost) * 100.0 if initial_cost > 0 else 0.0

    return WhatIfEquityResult(
        symbol=symbol.upper(),
        entry_date=entry_date,
        exit_date=exit_date,
        side=side_upper,
        shares=shares,
        entry_price=round(entry_price, 2),
        exit_price=round(exit_price, 2),
        initial_cost=round(initial_cost, 2),
        final_value=round(final_value, 2),
        realized_pnl=round(realized_pnl, 2),
        return_pct=round(return_pct, 2),
        max_gain_pct=round(max_gain_pct, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        exit_reason=exit_reason,
        timeline=timeline,
    )


def simulate_what_if_options(
    symbol: str,
    start_date: str,
    end_date: str,
    preset: OptionStructurePreset = "long_call",
    expiry_days: int = 30,
    contracts: int = 1,
    implied_volatility: float | None = None,
    width_pct: float = 0.05,
    profit_target_pct: float | None = None,
    stop_loss_pct: float | None = None,
    custom_legs: list[OptionLegSpec] | None = None,
    bars: pd.DataFrame | None = None,
) -> WhatIfOptionResult:
    """Replay a single-leg or multi-leg options play over a historical time interval.

    Uses real historical underlying OHLCV bars and Black-Scholes-Merton Greeks mark-to-market.
    """
    pre_entry_closes: pd.Series | None = None
    if bars is None:
        provider = get_data_provider()
        # Fetch 45 calendar days before start_date to estimate entry IV without look-ahead bias
        lookback_start = (
            datetime.fromisoformat(start_date) - timedelta(days=45)
        ).date().isoformat()
        full_df = provider.get_historical_bars(
            symbol=symbol, start_date=lookback_start, end_date=end_date, timeframe="1d"
        )
        start_ts = pd.Timestamp(start_date)
        if full_df.index.tz is not None and start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(full_df.index.tz)
        pre_entry_closes = full_df.loc[full_df.index < start_ts, "close"]
        df = full_df.loc[full_df.index >= start_ts].copy()
    else:
        df = bars.copy()

    if df.empty:
        raise ValueError(f"No data for {symbol} between {start_date} and {end_date}.")

    entry_ts = df.index[0]
    entry_spot = float(df["close"].iloc[0])
    if implied_volatility is not None:
        est_iv = implied_volatility
    elif pre_entry_closes is not None and len(pre_entry_closes) >= 5:
        est_iv = estimate_realized_volatility(pre_entry_closes, window=20)
    else:
        # Avoid peeking at future bars when custom offline bars lack pre-entry history
        est_iv = 0.30

    if custom_legs:
        legs = custom_legs
        label = f"Custom {len(legs)}-Leg Option Strategy"
        max_dte = max(leg.expiry_days for leg in legs)
    else:
        label, legs = build_option_structure(
            preset=preset,
            spot_price=entry_spot,
            expiry_days=expiry_days,
            contracts=contracts,
            implied_volatility=est_iv,
            width_pct=width_pct,
        )
        max_dte = expiry_days

    entry_pricing = price_option_legs(
        legs=legs, spot=entry_spot, elapsed_days=0, default_iv=est_iv
    )
    initial_value = entry_pricing["value"]  # >0 = debit paid, <0 = net credit received
    capital_at_risk = compute_option_capital_at_risk(
        legs=legs, initial_value=initial_value, spot=entry_spot
    )

    timeline: list[OptionTimelinePoint] = []
    max_profit = 0.0
    max_loss = 0.0
    exit_reason = "Held to End of Interval"
    final_val = initial_value
    exit_spot = entry_spot
    exit_date = str(entry_ts.date())

    for idx in range(len(df)):
        ts = df.index[idx]
        spot = float(df["close"].iloc[idx])
        elapsed_days = int((ts - entry_ts).days)
        dte = max(max_dte - elapsed_days, 0)

        # Estimate rolling IV strictly using past prices up to current bar (no look-ahead)
        if implied_volatility is not None:
            rolling_iv = implied_volatility
        else:
            past_closes = (
                pd.concat([pre_entry_closes, df["close"].iloc[: idx + 1]])
                if pre_entry_closes is not None and not pre_entry_closes.empty
                else df["close"].iloc[: idx + 1]
            )
            rolling_iv = 0.65 * est_iv + 0.35 * estimate_realized_volatility(
                past_closes, fallback=est_iv
            )
        pricing = price_option_legs(
            legs=legs,
            spot=spot,
            elapsed_days=elapsed_days,
            default_iv=rolling_iv,
            override_iv=rolling_iv if (custom_legs is None and implied_volatility is None) else None,
        )
        curr_val = pricing["value"]
        pnl = curr_val - initial_value
        ret_pct = (pnl / capital_at_risk) * 100.0 if capital_at_risk > 0 else 0.0

        max_profit = max(max_profit, pnl)
        max_loss = min(max_loss, pnl)

        timeline.append(
            OptionTimelinePoint(
                date=str(ts.date()),
                underlying_price=round(spot, 2),
                days_to_expiry=dte,
                position_value=round(curr_val, 2),
                unrealized_pnl=round(pnl, 2),
                return_pct=round(ret_pct, 2),
                net_delta=pricing["delta"],
                net_gamma=pricing["gamma"],
                net_theta=pricing["theta"],
                net_vega=pricing["vega"],
            )
        )

        final_val = curr_val
        exit_spot = spot
        exit_date = str(ts.date())

        if idx > 0:
            if profit_target_pct and profit_target_pct > 0 and (ret_pct / 100.0) >= profit_target_pct:
                exit_reason = f"Profit Target Hit (+{ret_pct:.1f}%)"
                break
            if stop_loss_pct and stop_loss_pct > 0 and (ret_pct / 100.0) <= -stop_loss_pct:
                exit_reason = f"Stop-Loss Hit ({ret_pct:.1f}%)"
                break
            if dte == 0:
                exit_reason = "Option Expiration (0 DTE)"
                break

    realized_pnl = final_val - initial_value
    final_ret_pct = (realized_pnl / capital_at_risk) * 100.0 if capital_at_risk > 0 else 0.0

    # Expiration payoff diagram across +-25% underlying price range
    spot_grid = np.linspace(entry_spot * 0.75, entry_spot * 1.25, 41)
    payoff_curve: list[dict[str, float]] = []
    for s in spot_grid:
        exp_pricing = price_option_legs(legs=legs, spot=float(s), days_remaining=0, default_iv=est_iv)
        payoff_curve.append(
            {
                "underlying_price": round(float(s), 2),
                "expiration_pnl": round(exp_pricing["value"] - initial_value, 2),
            }
        )

    return WhatIfOptionResult(
        symbol=symbol.upper(),
        strategy_label=label,
        entry_date=str(entry_ts.date()),
        exit_date=exit_date,
        entry_underlying_price=round(entry_spot, 2),
        exit_underlying_price=round(exit_spot, 2),
        initial_debit_or_credit=round(initial_value, 2),
        final_value=round(final_val, 2),
        realized_pnl=round(realized_pnl, 2),
        return_pct=round(final_ret_pct, 2),
        max_profit_seen=round(max_profit, 2),
        max_loss_seen=round(max_loss, 2),
        exit_reason=exit_reason,
        legs=legs,
        timeline=timeline,
        payoff_curve=payoff_curve,
    )
