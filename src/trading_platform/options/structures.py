"""Pre-built multi-leg option structures and valuation helpers."""

from __future__ import annotations

from typing import Literal

from trading_platform.models import OptionLegSpec, OptionSide, OptionType

from .black_scholes import black_scholes_greeks

OptionStructurePreset = Literal[
    "long_call",
    "long_put",
    "bull_call_spread",
    "bear_put_spread",
    "long_straddle",
    "iron_condor",
    "short_put",
]


def _round_strike(price: float) -> float:
    """Round strike to realistic option chain increments."""
    if price < 25:
        step = 0.5
    elif price < 200:
        step = 1.0
    else:
        step = 5.0
    return round(price / step) * step


def build_option_structure(
    preset: OptionStructurePreset,
    spot_price: float,
    expiry_days: int = 30,
    contracts: int = 1,
    implied_volatility: float | None = None,
    width_pct: float = 0.05,
) -> tuple[str, list[OptionLegSpec]]:
    """Construct realistic option legs for common retail & institutional strategies."""
    atm = _round_strike(spot_price)
    otm_call = _round_strike(spot_price * (1.0 + width_pct))
    otm_put = _round_strike(spot_price * (1.0 - width_pct))
    far_otm_call = _round_strike(spot_price * (1.0 + 2.0 * width_pct))
    far_otm_put = _round_strike(spot_price * (1.0 - 2.0 * width_pct))

    if otm_call <= atm:
        otm_call = atm + 1.0
    if otm_put >= atm:
        otm_put = max(1.0, atm - 1.0)
    if far_otm_call <= otm_call:
        far_otm_call = otm_call + 1.0
    if far_otm_put >= otm_put:
        far_otm_put = max(0.5, otm_put - 1.0)

    if preset == "long_call":
        return f"Long Call ({atm}C, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.CALL,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            )
        ]

    if preset == "long_put":
        return f"Long Put ({atm}P, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.PUT,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            )
        ]

    if preset == "short_put":
        return f"Cash-Secured Short Put ({otm_put}P, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.PUT,
                side=OptionSide.SHORT,
                strike=otm_put,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            )
        ]

    if preset == "bull_call_spread":
        return f"Bull Call Spread ({atm}C / {otm_call}C, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.CALL,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
            OptionLegSpec(
                option_type=OptionType.CALL,
                side=OptionSide.SHORT,
                strike=otm_call,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
        ]

    if preset == "bear_put_spread":
        return f"Bear Put Spread ({atm}P / {otm_put}P, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.PUT,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
            OptionLegSpec(
                option_type=OptionType.PUT,
                side=OptionSide.SHORT,
                strike=otm_put,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
        ]

    if preset == "long_straddle":
        return f"Long Straddle ({atm}C + {atm}P, {expiry_days} DTE)", [
            OptionLegSpec(
                option_type=OptionType.CALL,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
            OptionLegSpec(
                option_type=OptionType.PUT,
                side=OptionSide.LONG,
                strike=atm,
                expiry_days=expiry_days,
                contracts=contracts,
                implied_volatility=implied_volatility,
            ),
        ]

    if preset == "iron_condor":
        return (
            f"Iron Condor ({far_otm_put}P/{otm_put}P - {otm_call}C/{far_otm_call}C, {expiry_days} DTE)",
            [
                OptionLegSpec(
                    option_type=OptionType.PUT,
                    side=OptionSide.LONG,
                    strike=far_otm_put,
                    expiry_days=expiry_days,
                    contracts=contracts,
                    implied_volatility=implied_volatility,
                ),
                OptionLegSpec(
                    option_type=OptionType.PUT,
                    side=OptionSide.SHORT,
                    strike=otm_put,
                    expiry_days=expiry_days,
                    contracts=contracts,
                    implied_volatility=implied_volatility,
                ),
                OptionLegSpec(
                    option_type=OptionType.CALL,
                    side=OptionSide.SHORT,
                    strike=otm_call,
                    expiry_days=expiry_days,
                    contracts=contracts,
                    implied_volatility=implied_volatility,
                ),
                OptionLegSpec(
                    option_type=OptionType.CALL,
                    side=OptionSide.LONG,
                    strike=far_otm_call,
                    expiry_days=expiry_days,
                    contracts=contracts,
                    implied_volatility=implied_volatility,
                ),
            ],
        )

    raise ValueError(f"Unsupported option structure preset: {preset}")


def price_option_legs(
    legs: list[OptionLegSpec],
    spot: float,
    days_remaining: int,
    default_iv: float,
    risk_free_rate: float = 0.045,
) -> dict[str, float]:
    """Price a multi-leg option position (100 shares multiplier per contract)."""
    total_value = 0.0
    net_delta = 0.0
    net_gamma = 0.0
    net_theta = 0.0
    net_vega = 0.0

    t_years = max(days_remaining, 0) / 365.0

    for leg in legs:
        sign = 1.0 if leg.side == OptionSide.LONG else -1.0
        iv = leg.implied_volatility if leg.implied_volatility is not None else default_iv
        greeks = black_scholes_greeks(
            spot=spot,
            strike=leg.strike,
            time_to_expiry_years=t_years,
            volatility=iv,
            option_type=leg.option_type,
            risk_free_rate=risk_free_rate,
        )
        multiplier = sign * leg.contracts * 100.0
        total_value += greeks.price * multiplier
        net_delta += greeks.delta * multiplier
        net_gamma += greeks.gamma * multiplier
        net_theta += greeks.theta * multiplier
        net_vega += greeks.vega * multiplier

    return {
        "value": round(total_value, 2),
        "delta": round(net_delta, 3),
        "gamma": round(net_gamma, 4),
        "theta": round(net_theta, 3),
        "vega": round(net_vega, 3),
    }
