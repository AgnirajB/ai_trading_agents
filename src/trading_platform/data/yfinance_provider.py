"""Yahoo Finance market data provider (zero-key default for historical backtesting)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf

from .base import MarketDataProvider


class YFinanceDataProvider(MarketDataProvider):
    """Fetches real-world historical bars, fundamentals, and news via yfinance."""

    def get_historical_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1d",
    ) -> pd.DataFrame:
        interval_map = {
            "1d": "1d",
            "1h": "60m",
            "15m": "15m",
            "5m": "5m",
            "1wk": "1wk",
        }
        interval = interval_map.get(timeframe, "1d")

        df = yf.download(
            tickers=symbol.upper(),
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False,
        )

        if df is None or df.empty:
            raise ValueError(
                f"No historical market data returned for {symbol} "
                f"between {start_date} and {end_date} (timeframe={timeframe})."
            )

        # Handle MultiIndex columns returned by newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0].lower() for col in df.columns]
        else:
            df.columns = [str(col).lower() for col in df.columns]

        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected OHLCV columns {missing} for {symbol}.")

        out = df[required].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None)
        out = out.dropna(subset=["close"]).sort_index()
        return out

    def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        try:
            ticker = yf.Ticker(symbol.upper())
            info = ticker.info or {}
            return {
                "symbol": symbol.upper(),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "profit_margins": info.get("profitMargins"),
                "revenue_growth": info.get("revenueGrowth"),
                "beta": info.get("beta"),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            }
        except Exception:
            return {"symbol": symbol.upper()}

    def get_recent_news(self, symbol: str, limit: int = 5) -> list[dict[str, str]]:
        try:
            ticker = yf.Ticker(symbol.upper())
            raw_news = ticker.news or []
            results: list[dict[str, str]] = []
            for item in raw_news[:limit]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title") or ""
                publisher = (
                    (content.get("provider") or {}).get("displayName")
                    or item.get("publisher")
                    or "Market News"
                )
                if title:
                    results.append({"title": title, "publisher": str(publisher)})
            return results
        except Exception:
            return []
