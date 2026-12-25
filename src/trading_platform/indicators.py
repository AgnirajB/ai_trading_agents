"""Deterministic technical indicators (pre-computed before strategies or LLMs)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach standard technical indicators to an OHLCV DataFrame without look-ahead."""
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    # Moving averages
    out["sma_20"] = close.rolling(window=20, min_periods=1).mean()
    out["sma_50"] = close.rolling(window=50, min_periods=1).mean()
    out["sma_200"] = close.rolling(window=200, min_periods=1).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # MACD
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    pure_gain = (avg_loss == 0) & (avg_gain > 0)
    rsi = rsi.mask(pure_gain, 100.0)
    out["rsi_14"] = rsi.fillna(50.0)

    # Bollinger Bands (20, 2)
    std_20 = close.rolling(window=20, min_periods=5).std().fillna(0.0)
    out["bb_mid"] = out["sma_20"]
    out["bb_upper"] = out["bb_mid"] + 2.0 * std_20
    out["bb_lower"] = out["bb_mid"] - 2.0 * std_20

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(window=14, min_periods=1).mean()

    # 20-day realized annualized volatility
    log_ret = np.log(close / close.shift(1))
    out["realized_vol_20"] = (
        log_ret.rolling(window=20, min_periods=5).std() * np.sqrt(252)
    ).fillna(0.25)

    return out
