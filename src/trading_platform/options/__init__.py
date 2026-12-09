"""Options pricing, analytical Greeks, multi-leg builders, and 2D scenario heatmaps."""

from .black_scholes import black_scholes_greeks, estimate_realized_volatility
from .heatmap import generate_options_heatmap
from .structures import (
    build_option_structure,
    compute_option_capital_at_risk,
    price_option_legs,
)

__all__ = [
    "black_scholes_greeks",
    "estimate_realized_volatility",
    "build_option_structure",
    "compute_option_capital_at_risk",
    "price_option_legs",
    "generate_options_heatmap",
]
