"""2D Options Scenario Heatmap (Price x Time) with IV Crush / Expansion modeling."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from trading_platform.models import OptionLegSpec

from .structures import compute_option_capital_at_risk, price_option_legs


class OptionsHeatmapResult(BaseModel):
    entry_spot: float
    entry_iv: float
    scenario_iv: float
    iv_shift_pct: float
    initial_value: float
    capital_at_risk: float
    prices: list[float]
    days_elapsed: list[int]
    pnl_matrix: list[list[float]]  # shape: [len(prices)][len(days_elapsed)]
    return_pct_matrix: list[list[float]]


def generate_options_heatmap(
    legs: list[OptionLegSpec],
    spot: float,
    entry_iv: float = 0.30,
    iv_shift_pct: float = 0.0,
    price_range_pct: float = 0.20,
    price_steps: int = 19,
    time_steps: int = 11,
) -> OptionsHeatmapResult:
    """Generate an OptionStrat-style 2D PnL & ROI matrix across underlying price and time.

    `iv_shift_pct` models IV crush/expansion (e.g., -0.25 reduces IV by 25 percentage points
    or 25% relative; here we apply relative scaling `entry_iv * (1 + iv_shift_pct)` clamped >= 0.05).
    """
    if not legs:
        raise ValueError("At least one option leg is required for heatmap generation.")
    if spot <= 0:
        raise ValueError("Underlying spot price must be positive.")
    if price_range_pct <= 0.0 or price_range_pct >= 0.99:
        raise ValueError("price_range_pct must be strictly between 0.0 and 0.99.")

    max_dte = max(leg.expiry_days for leg in legs)
    entry_pricing = price_option_legs(
        legs=legs, spot=spot, elapsed_days=0, default_iv=entry_iv
    )
    initial_value = entry_pricing["value"]
    capital_at_risk = compute_option_capital_at_risk(legs, initial_value, spot)

    scenario_iv = max(entry_iv * (1.0 + iv_shift_pct), 0.05)

    # Clear per-leg IV override so scenario IV shift applies cleanly across all legs
    shifted_legs = [
        leg.model_copy(
            update={
                "implied_volatility": max(
                    (leg.implied_volatility or entry_iv) * (1.0 + iv_shift_pct), 0.05
                )
            }
        )
        for leg in legs
    ]

    price_grid = np.linspace(
        spot * (1.0 - price_range_pct), spot * (1.0 + price_range_pct), max(5, price_steps)
    )
    day_grid = sorted(
        {int(round(d)) for d in np.linspace(0, max_dte, max(2, time_steps))}
    )

    pnl_matrix: list[list[float]] = []
    ret_matrix: list[list[float]] = []

    for px in price_grid:
        pnl_row: list[float] = []
        ret_row: list[float] = []
        for elapsed in day_grid:
            val = price_option_legs(
                legs=shifted_legs,
                spot=float(px),
                elapsed_days=elapsed,
                default_iv=scenario_iv,
            )["value"]
            pnl = round(val - initial_value, 2)
            ret_pct = round((pnl / capital_at_risk) * 100.0, 1) if capital_at_risk > 0 else 0.0
            pnl_row.append(pnl)
            ret_row.append(ret_pct)
        pnl_matrix.append(pnl_row)
        ret_matrix.append(ret_row)

    return OptionsHeatmapResult(
        entry_spot=round(spot, 2),
        entry_iv=round(entry_iv, 4),
        scenario_iv=round(scenario_iv, 4),
        iv_shift_pct=round(iv_shift_pct, 4),
        initial_value=round(initial_value, 2),
        capital_at_risk=round(capital_at_risk, 2),
        prices=[round(float(p), 2) for p in price_grid],
        days_elapsed=day_grid,
        pnl_matrix=pnl_matrix,
        return_pct_matrix=ret_matrix,
    )
