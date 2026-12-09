"""Central registry for discovering and instantiating trading strategies."""

from __future__ import annotations

from typing import Any

from .ai_committee import AICommitteeStrategy
from .base import BaseStrategy
from .equity_strategies import (
    BollingerBreakoutStrategy,
    BuyAndHoldStrategy,
    MACDMomentumStrategy,
    RSIMeanReversionStrategy,
    SMACrossoverStrategy,
)

STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    "sma_crossover": SMACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "macd_momentum": MACDMomentumStrategy,
    "bollinger_breakout": BollingerBreakoutStrategy,
    "ai_committee": AICommitteeStrategy,
    "buy_and_hold": BuyAndHoldStrategy,
}


def list_strategies() -> list[dict[str, str]]:
    return [
        {"id": key, "name": cls.name, "description": cls.description}
        for key, cls in STRATEGY_REGISTRY.items()
    ]


def create_strategy(strategy_id: str, **params: Any) -> BaseStrategy:
    key = strategy_id.lower().strip()
    if key not in STRATEGY_REGISTRY:
        available = ", ".join(STRATEGY_REGISTRY.keys())
        raise ValueError(f"Unknown strategy '{strategy_id}'. Available: {available}")
    return STRATEGY_REGISTRY[key](**params)
