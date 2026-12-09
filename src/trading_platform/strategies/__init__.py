"""Pluggable trading strategies (quantitative, options, and multi-agent AI)."""

from .base import BaseStrategy
from .registry import STRATEGY_REGISTRY, create_strategy, list_strategies

__all__ = ["BaseStrategy", "STRATEGY_REGISTRY", "create_strategy", "list_strategies"]
