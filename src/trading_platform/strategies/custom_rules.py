"""Safe No-Code & Natural-Language Strategy Rule Builder (ZERO eval/exec).

Allows users to define strategies either via structured conditions or plain English, e.g.:
  "Buy when RSI < 30 and price > 200 SMA, exit when RSI > 70, take profit 12%, stop loss 5%"
"""

from __future__ import annotations

import operator
import re
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from trading_platform.models import SignalAction, TradeSignal

from .base import BaseStrategy

_OPS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}

# Whitelisted indicator/column aliases -> DataFrame column names
_FIELD_ALIASES: dict[str, str] = {
    "price": "close",
    "close": "close",
    "open": "open",
    "high": "high",
    "low": "low",
    "volume": "volume",
    "rsi": "rsi_14",
    "rsi_14": "rsi_14",
    "sma20": "sma_20",
    "sma_20": "sma_20",
    "20 sma": "sma_20",
    "sma50": "sma_50",
    "sma_50": "sma_50",
    "50 sma": "sma_50",
    "sma200": "sma_200",
    "sma_200": "sma_200",
    "200 sma": "sma_200",
    "ema12": "ema_12",
    "ema_12": "ema_12",
    "ema26": "ema_26",
    "ema_26": "ema_26",
    "macd": "macd",
    "macd_signal": "macd_signal",
    "macd_hist": "macd_hist",
    "bb_upper": "bb_upper",
    "bb_lower": "bb_lower",
    "bb_mid": "bb_mid",
    "atr": "atr_14",
    "atr_14": "atr_14",
}

_CLAUSE_RE = re.compile(
    r"(?P<left>200\s*sma|50\s*sma|20\s*sma|[a-zA-Z_][a-zA-Z0-9_]*)\s*"
    r"(?P<op><=|>=|==|<|>)\s*"
    r"(?P<right>200\s*sma|50\s*sma|20\s*sma|[a-zA-Z_][a-zA-Z0-9_]*|-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


class RuleCondition(BaseModel):
    left: str
    op: Literal["<", "<=", ">", ">=", "=="]
    right: str | float

    @field_validator("left")
    @classmethod
    def _validate_left(cls, value: str) -> str:
        return _normalize_field(value)

    @field_validator("right")
    @classmethod
    def _validate_right(cls, value: str | float) -> str | float:
        if isinstance(value, str):
            return _normalize_field(value)
        return float(value)


class CustomRuleSpec(BaseModel):
    name: str = "custom_rule_strategy"
    entry_conditions: list[RuleCondition] = Field(min_length=1)
    exit_conditions: list[RuleCondition] = Field(default_factory=list)
    stop_loss_pct: float = Field(default=0.08, ge=0.0, le=1.0)
    take_profit_pct: float = Field(default=0.20, ge=0.0, le=5.0)
    position_weight: float = Field(default=0.25, gt=0.0, le=1.0)


def _normalize_field(token: str) -> str:
    key = re.sub(r"\s+", " ", token.strip().lower())
    if key in _FIELD_ALIASES:
        return _FIELD_ALIASES[key]
    raise ValueError(
        f"Unsupported indicator/field '{token}'. Supported: {', '.join(sorted(set(_FIELD_ALIASES.values())))}"
    )


def _parse_clauses(text: str) -> list[RuleCondition]:
    conditions: list[RuleCondition] = []
    for match in _CLAUSE_RE.finditer(text):
        left_col = _normalize_field(match.group("left"))
        op_str = match.group("op")
        raw_right = match.group("right").strip()
        try:
            right_val: str | float = float(raw_right)
        except ValueError:
            right_val = _normalize_field(raw_right)
        conditions.append(RuleCondition(left=left_col, op=op_str, right=right_val))  # type: ignore[arg-type]
    return conditions


def parse_natural_language_rule(
    rule_text: str, name: str = "custom_nl_strategy"
) -> CustomRuleSpec:
    """Safely parse a plain-English trading rule into a deterministic `CustomRuleSpec`.

    Example:
      "Buy when RSI < 30 and price > 200 SMA, exit when RSI > 70, take profit 12%, stop loss 5%"
    """
    text = rule_text.strip()
    if not text:
        raise ValueError("Rule text cannot be empty.")

    # Extract optional stop-loss / take-profit percentages
    sl_pct = 0.08
    tp_pct = 0.20

    sl_match = re.search(
        r"(?:stop[\s_-]*loss|sl)\s*(?:at|of|=)?\s*-?(\d+(?:\.\d+)?)\s*%", text, re.I
    )
    if sl_match:
        sl_pct = min(max(float(sl_match.group(1)) / 100.0, 0.0), 1.0)
    else:
        neg_match = re.search(r"-\s*(\d+(?:\.\d+)?)\s*%", text)
        if neg_match:
            sl_pct = min(max(float(neg_match.group(1)) / 100.0, 0.0), 1.0)

    tp_match = re.search(
        r"(?:take[\s_-]*profit|tp|target)\s*(?:at|of|=)?\s*\+?(\d+(?:\.\d+)?)\s*%", text, re.I
    )
    if tp_match:
        tp_pct = min(max(float(tp_match.group(1)) / 100.0, 0.0), 5.0)
    else:
        pos_match = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*%", text)
        if pos_match:
            tp_pct = min(max(float(pos_match.group(1)) / 100.0, 0.0), 5.0)

    # Split entry vs exit clauses on "exit" or "sell"
    parts = re.split(r"\b(?:exit|sell)\b", text, maxsplit=1, flags=re.I)
    entry_part = parts[0]
    exit_part = parts[1] if len(parts) > 1 else ""

    entry_conds = _parse_clauses(entry_part)
    exit_conds = _parse_clauses(exit_part)

    if not entry_conds:
        raise ValueError(
            "Could not parse any entry conditions. Try e.g.: "
            "'Buy when RSI < 35 and price > 50 SMA, exit when RSI > 70, stop loss 5%, take profit 15%'."
        )

    return CustomRuleSpec(
        name=name,
        entry_conditions=entry_conds,
        exit_conditions=exit_conds,
        stop_loss_pct=sl_pct,
        take_profit_pct=tp_pct,
    )


class CustomRuleStrategy(BaseStrategy):
    """Executes a validated `CustomRuleSpec` deterministically without eval()."""

    name = "custom_rule"
    description = "User-defined No-Code / Natural-Language trading rule strategy."

    def __init__(self, spec: CustomRuleSpec, **kwargs: Any):
        super().__init__(spec=spec.model_dump(), **kwargs)
        self.spec = spec
        self.name = spec.name

    @staticmethod
    def _eval_condition(row: pd.Series, cond: RuleCondition) -> bool:
        left_val = float(row[cond.left])
        right_val = (
            float(cond.right)
            if isinstance(cond.right, (int, float))
            else float(row[cond.right])
        )
        return _OPS[cond.op](left_val, right_val)

    def generate_signal(
        self, symbol: str, history: pd.DataFrame, has_position: bool = False
    ) -> TradeSignal:
        ts = history.index[-1].to_pydatetime()
        if len(history) < 20:
            return TradeSignal(
                timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="Warmup"
            )
        row = history.iloc[-1]

        if not has_position and all(
            self._eval_condition(row, c) for c in self.spec.entry_conditions
        ):
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.BUY,
                confidence=0.85,
                target_weight=self.spec.position_weight,
                stop_loss_pct=self.spec.stop_loss_pct,
                take_profit_pct=self.spec.take_profit_pct,
                reason=f"Custom entry rules matched ({len(self.spec.entry_conditions)} conditions)",
            )

        if (
            has_position
            and self.spec.exit_conditions
            and any(self._eval_condition(row, c) for c in self.spec.exit_conditions)
        ):
            return TradeSignal(
                timestamp=ts,
                symbol=symbol,
                action=SignalAction.SELL,
                confidence=0.85,
                reason="Custom exit rule matched",
            )

        return TradeSignal(
            timestamp=ts, symbol=symbol, action=SignalAction.HOLD, reason="No rule trigger"
        )
