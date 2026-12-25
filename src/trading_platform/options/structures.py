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
    """Round strike to realistic option chain increments (always positive)."""
    if price < 25:
        step = 0.5
    elif price < 200:
        step = 1.0
    else:
        step = 5.0
    return max(0.5, round(price / step) * step)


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

    step = 0.5 if spot_price < 25 else 1.0
    if otm_call <= atm:
        otm_call = atm + step
    if otm_put >= atm:
        otm_put = max(0.25, atm - step)
    if far_otm_call <= otm_call:
        far_otm_call = otm_call + step
    if far_otm_put >= otm_put:
        far_otm_put = max(0.10, otm_put - step)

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
    days_remaining: int | None = None,
    default_iv: float = 0.30,
    risk_free_rate: float = 0.045,
    elapsed_days: int | None = None,
    override_iv: float | None = None,
) -> dict[str, float]:
    """Price a multi-leg option position (100 shares multiplier per contract).

    If `elapsed_days` is provided, each leg uses its own remaining DTE
    (`max(leg.expiry_days - elapsed_days, 0)`), enabling calendar/diagonal spreads.
    If `override_iv` is provided, it overrides per-leg `implied_volatility` (used
    for rolling mark-to-market volatility updates).
    """
    total_value = 0.0
    net_delta = 0.0
    net_gamma = 0.0
    net_theta = 0.0
    net_vega = 0.0

    for leg in legs:
        sign = 1.0 if leg.side == OptionSide.LONG else -1.0
        if override_iv is not None:
            iv = override_iv
        else:
            iv = leg.implied_volatility if leg.implied_volatility is not None else default_iv
        if elapsed_days is not None:
            leg_dte = max(leg.expiry_days - elapsed_days, 0)
        else:
            leg_dte = max(days_remaining if days_remaining is not None else leg.expiry_days, 0)
        t_years = leg_dte / 365.0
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


def compute_option_capital_at_risk(
    legs: list[OptionLegSpec], initial_value: float, spot: float
) -> float:
    """Compute realistic capital-at-risk denominator for option return % calculations.

    - Net debit trades (long call/put, debit spreads, straddles): max risk is the debit paid
      (unless there is an uncovered short leg).
    - Defined-risk credit spreads / iron condors: max risk is max wing width minus credit received.
    - Naked/cash-secured short put or uncovered ratio spread: collateral is strike * 100 * contracts minus credit.
    """
    short_legs = [leg for leg in legs if leg.side == OptionSide.SHORT]

    # Pure long / debit structures with no short legs
    if not short_legs:
        return max(abs(initial_value), 1.0)

    # Check if every short option type is covered by at least as many long contracts of the same type
    short_calls = sum(leg.contracts for leg in legs if leg.side == OptionSide.SHORT and leg.option_type == OptionType.CALL)
    long_calls = sum(leg.contracts for leg in legs if leg.side == OptionSide.LONG and leg.option_type == OptionType.CALL)
    short_puts = sum(leg.contracts for leg in legs if leg.side == OptionSide.SHORT and leg.option_type == OptionType.PUT)
    long_puts = sum(leg.contracts for leg in legs if leg.side == OptionSide.LONG and leg.option_type == OptionType.PUT)

    is_defined_risk = (
        (short_calls == 0 or long_calls >= short_calls)
        and (short_puts == 0 or long_puts >= short_puts)
    )

    if is_defined_risk:
        call_strikes = sorted(leg.strike for leg in legs if leg.option_type == OptionType.CALL)
        put_strikes = sorted(leg.strike for leg in legs if leg.option_type == OptionType.PUT)
        max_width = 0.0
        if short_calls > 0 and len(call_strikes) >= 2:
            max_width = max(max_width, (call_strikes[-1] - call_strikes[0]) * short_calls)
        if short_puts > 0 and len(put_strikes) >= 2:
            max_width = max(max_width, (put_strikes[-1] - put_strikes[0]) * short_puts)
        if initial_value > 0:
            # Debit spread: max loss is debit paid
            return max(initial_value, 1.0)
        # Credit spread / Iron Condor: max loss = wing width * 100 * short contracts - credit received
        credit = abs(initial_value)
        spread_risk = max_width * 100.0 - credit
        return max(spread_risk, credit, 1.0)

    # Uncovered / cash-secured short option or ratio spread fallback
    short_collateral = sum(leg.strike * 100.0 * leg.contracts for leg in short_legs)
    return max(short_collateral - max(-initial_value, 0.0), spot * 100.0 * 0.20, 1.0)
