"""Factory for selecting the configured market data provider."""

from __future__ import annotations

from trading_platform.config import get_settings

from .alpaca_provider import AlpacaDataProvider
from .base import MarketDataProvider
from .yfinance_provider import YFinanceDataProvider


def get_data_provider(preference: str | None = None) -> MarketDataProvider:
    """Return AlpacaDataProvider if configured and selected, else YFinanceDataProvider."""
    settings = get_settings()
    choice = (preference or settings.data_provider).lower()

    if choice == "alpaca":
        return AlpacaDataProvider()
    if choice == "auto" and settings.has_alpaca_credentials:
        try:
            return AlpacaDataProvider()
        except Exception:
            return YFinanceDataProvider()
    return YFinanceDataProvider()
