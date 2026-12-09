"""Built-in quantitative equity trading strategies."""

from __future__ import annotations

import pandas as pd

from trading_platform.models import SignalAction, TradeSignal

from .base import BaseStrategy


class BuyAndHoldStrategy(BaseStrategy):
    name = "buy_and_hold"
    description = "Baseline strategy: buys on the first available bar and holds until the end."

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if not has_position:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=1.0,
                target_weight=0.95,
                stop_loss_pct=0.0,
                take_profit_pct=0.0,
                reason="Initial Buy & Hold entry",
            )
        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Holding"
        )


class SMACrossoverStrategy(BaseStrategy):
    name = "sma_crossover"
    description = (
        "Trend-following Moving Average Crossover: buys when fast SMA crosses above slow SMA "
        "and exits when fast SMA crosses below slow SMA."
    )

    def __init__(self, fast_window: int = 10, slow_window: int = 30, **kwargs):
        super().__init__(fast_window=fast_window, slow_window=slow_window, **kwargs)
        self.fast_window = int(fast_window)
        self.slow_window = int(slow_window)

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if len(history) < self.slow_window + 2:
            return TradeSignal(
                timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Warmup period"
            )

        close = history["close"]
        fast = close.rolling(self.fast_window).mean()
        slow = close.rolling(self.slow_window).mean()

        prev_diff = float(fast.iloc[-2] - slow.iloc[-2])
        curr_diff = float(fast.iloc[-1] - slow.iloc[-1])

        if not has_position and prev_diff <= 0 and curr_diff > 0:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=0.80,
                target_weight=0.25,
                reason=f"Golden Cross: SMA({self.fast_window}) crossed above SMA({self.slow_window})",
            )

        if has_position and prev_diff >= 0 and curr_diff < 0:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.SELL,
                confidence=0.85,
                reason=f"Death Cross: SMA({self.fast_window}) crossed below SMA({self.slow_window})",
            )

        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="No crossover"
        )


class RSIMeanReversionStrategy(BaseStrategy):
    name = "rsi_mean_reversion"
    description = (
        "Mean-reversion strategy: buys when RSI(14) is oversold near/below the lower Bollinger Band "
        "and exits when RSI recovers to overbought territory."
    )

    def __init__(self, oversold: float = 32.0, overbought: float = 68.0, **kwargs):
        super().__init__(oversold=oversold, overbought=overbought, **kwargs)
        self.oversold = float(oversold)
        self.overbought = float(overbought)

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if len(history) < 20:
            return TradeSignal(
                timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Warmup period"
            )

        row = history.iloc[-1]
        rsi = float(row["rsi_14"])
        close = float(row["close"])
        bb_lower = float(row["bb_lower"])
        bb_upper = float(row["bb_upper"])

        if not has_position and (rsi <= self.oversold or close <= bb_lower):
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=0.78,
                target_weight=0.25,
                reason=f"Oversold reversion setup (RSI={rsi:.1f}, Close={close:.2f}, BB_Low={bb_lower:.2f})",
            )

        if has_position and (rsi >= self.overbought or close >= bb_upper):
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.SELL,
                confidence=0.82,
                reason=f"Overbought exit (RSI={rsi:.1f}, Close={close:.2f}, BB_High={bb_upper:.2f})",
            )

        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason=f"RSI neutral ({rsi:.1f})"
        )


class MACDMomentumStrategy(BaseStrategy):
    name = "macd_momentum"
    description = (
        "Momentum strategy: enters on positive MACD histogram crossover above the 50-day trend filter "
        "and exits when MACD momentum turns negative."
    )

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if len(history) < 35:
            return TradeSignal(
                timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Warmup period"
            )

        prev = history.iloc[-2]
        curr = history.iloc[-1]

        prev_hist = float(prev["macd_hist"])
        curr_hist = float(curr["macd_hist"])
        above_trend = float(curr["close"]) >= float(curr["sma_50"]) * 0.98

        if not has_position and prev_hist <= 0 < curr_hist and above_trend:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=0.82,
                target_weight=0.25,
                reason=f"Bullish MACD crossover (hist={curr_hist:.3f}) in uptrend",
            )

        if has_position and prev_hist >= 0 > curr_hist:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.SELL,
                confidence=0.80,
                reason=f"Bearish MACD momentum shift (hist={curr_hist:.3f})",
            )

        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="No MACD trigger"
        )


class BollingerBreakoutStrategy(BaseStrategy):
    name = "bollinger_breakout"
    description = (
        "Volatility breakout strategy: buys when price breaks above the upper Bollinger Band with "
        "confirming momentum, and exits when price falls back below the 20-day midline."
    )

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if len(history) < 25:
            return TradeSignal(
                timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Warmup period"
            )

        curr = history.iloc[-1]
        close = float(curr["close"])
        bb_upper = float(curr["bb_upper"])
        bb_mid = float(curr["bb_mid"])
        rsi = float(curr["rsi_14"])

        if not has_position and close > bb_upper and 52.0 <= rsi <= 78.0:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=0.76,
                target_weight=0.22,
                reason=f"Upper Bollinger breakout (Close={close:.2f} > Upper={bb_upper:.2f})",
            )

        if has_position and close < bb_mid:
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.SELL,
                confidence=0.80,
                reason=f"Midline trend breakdown (Close={close:.2f} < Mid={bb_mid:.2f})",
            )

        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Inside bands"
        )
