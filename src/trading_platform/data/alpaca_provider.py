"""Alpaca Market Data provider for equities & options bars/snapshots."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from trading_platform.config import get_settings

from .base import MarketDataProvider


class AlpacaDataProvider(MarketDataProvider):
    """Fetches historical market data via Alpaca's official `alpaca-py` SDK."""

    def __init__(self, api_key: str | None = None, secret_key: str | None = None):
        settings = get_settings()
        self.api_key = api_key or settings.alpaca_api_key
        self.secret_key = secret_key or settings.alpaca_secret_key
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "Alpaca API credentials are required for AlpacaDataProvider."
            )

        from alpaca.data.historical import StockHistoricalDataClient

        self._client = StockHistoricalDataClient(
            api_key=self.api_key, secret_key=self.secret_key
        )

    def get_historical_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1d",
    ) -> pd.DataFrame:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        tf_map = {
            "1d": TimeFrame.Day,
            "1h": TimeFrame.Hour,
            "15m": TimeFrame(15, TimeFrameUnit.Minute),
            "5m": TimeFrame(5, TimeFrameUnit.Minute),
            "1wk": TimeFrame.Week,
        }
        tf = tf_map.get(timeframe, TimeFrame.Day)

        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=tf,
            start=datetime.fromisoformat(start_date),
            end=datetime.fromisoformat(end_date),
        )
        bars = self._client.get_stock_bars(request)
        df = bars.df
        if df is None or df.empty:
            raise ValueError(
                f"Alpaca returned no historical bars for {symbol} ({start_date}..{end_date})."
            )

        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol.upper(), level="symbol")

        out = df[["open", "high", "low", "close", "volume"]].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None)
        return out.sort_index()

    def get_option_chain_snapshot(self, underlying_symbol: str) -> dict[str, Any]:
        """Fetch live/delayed option chain snapshots with Greeks from Alpaca."""
        from alpaca.data.historical.option import OptionHistoricalDataClient
        from alpaca.data.requests import OptionChainRequest

        opt_client = OptionHistoricalDataClient(
            api_key=self.api_key, secret_key=self.secret_key
        )
        req = OptionChainRequest(underlying_symbol=underlying_symbol.upper())
        chain = opt_client.get_option_chain(req)
        return {k: v.model_dump() if hasattr(v, "model_dump") else str(v) for k, v in chain.items()}
