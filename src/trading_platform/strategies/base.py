"""Unified strategy interface shared across historical backtests and live paper trading."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from trading_platform.models import TradeSignal


class BaseStrategy(ABC):
    """Base class for all strategies.

    Strategies receive historical bars strictly up to `as_of_idx` (no look-ahead)
    and emit a standardized `TradeSignal`.
    """

    name: str = "base_strategy"
    description: str = ""

    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        history: pd.DataFrame,
        has_position: bool = False,
    ) -> TradeSignal:
        """Evaluate market history ending at the latest bar and emit a TradeSignal."""
