"""Abstract interface for market data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class MarketDataProvider(ABC):
    """Unified market data provider returning standardized OHLCV DataFrames."""

    @abstractmethod
    def get_historical_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1d",
    ) -> pd.DataFrame:
        """Return DataFrame indexed by DatetimeIndex with columns:
        ['open', 'high', 'low', 'close', 'volume'].
        """

    def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        """Return lightweight fundamental snapshot if available."""
        return {}

    def get_recent_news(self, symbol: str, limit: int = 5) -> list[dict[str, str]]:
        """Return recent headline summaries if available."""
        return []
