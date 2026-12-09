"""Black-Scholes-Merton pricing & analytical Greeks for equity options."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from trading_platform.models import OptionGreeks, OptionType


def black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    option_type: OptionType = OptionType.CALL,
    risk_free_rate: float = 0.045,
) -> OptionGreeks:
    """Compute theoretical option price and Greeks using Black-Scholes-Merton.

    Handles expiration (`time_to_expiry_years <= 0`) gracefully by returning
    exact intrinsic value and boundary Greeks.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike prices must be strictly positive.")

    t = max(time_to_expiry_years, 0.0)
    sigma = max(volatility, 1e-4)
    r = risk_free_rate

    if t <= 1e-6:
        if option_type == OptionType.CALL:
            intrinsic = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            intrinsic = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return OptionGreeks(
            price=round(intrinsic, 4),
            delta=round(delta, 4),
            gamma=0.0,
            theta=0.0,
            vega=0.0,
            rho=0.0,
        )

    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    pdf_d1 = norm.pdf(d1)
    disc = math.exp(-r * t)

    if option_type == OptionType.CALL:
        price = spot * norm.cdf(d1) - strike * disc * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2 * sqrt_t)
            - r * strike * disc * norm.cdf(d2)
        )
        rho = strike * t * disc * norm.cdf(d2) / 100.0
    else:
        price = strike * disc * norm.cdf(-d2) - spot * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2 * sqrt_t)
            + r * strike * disc * norm.cdf(-d2)
        )
        rho = -strike * t * disc * norm.cdf(-d2) / 100.0

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = (spot * pdf_d1 * sqrt_t) / 100.0  # per 1% change in IV
    theta_daily = theta_annual / 365.0

    return OptionGreeks(
        price=round(max(price, 0.0), 4),
        delta=round(delta, 4),
        gamma=round(gamma, 6),
        theta=round(theta_daily, 4),
        vega=round(vega, 4),
        rho=round(rho, 4),
    )


def estimate_realized_volatility(
    closes: pd.Series, window: int = 20, fallback: float = 0.30
) -> float:
    """Estimate annualized realized volatility from daily closing prices."""
    if len(closes) < 5:
        return fallback
    log_returns = np.log(closes / closes.shift(1)).dropna()
    if len(log_returns) < 2:
        return fallback
    recent = log_returns.tail(window)
    vol = float(recent.std() * math.sqrt(252))
    if math.isnan(vol) or vol < 0.05:
        return fallback
    return min(max(vol, 0.05), 3.0)
