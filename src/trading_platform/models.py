"""Core domain models for market data, orders, options, backtests, and AI agents."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class AssetType(str, Enum):
    EQUITY = "EQUITY"
    OPTION = "OPTION"


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


class OptionSide(str, Enum):
    LONG = "long"
    SHORT = "short"


class TradeSignal(BaseModel):
    """Standardized signal emitted by any strategy (quant, options, or AI)."""

    timestamp: datetime
    symbol: str
    action: SignalAction
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    target_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stop_loss_pct: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    take_profit_pct: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TradeRecord(BaseModel):
    """A completed or executed simulated trade."""

    entry_date: str
    exit_date: Optional[str] = None
    symbol: str
    asset_type: AssetType = AssetType.EQUITY
    side: str  # "LONG" or "SHORT"
    quantity: float
    entry_price: float
    exit_price: Optional[float] = None
    pnl: float = 0.0
    return_pct: float = 0.0
    fees: float = 0.0
    reason: str = ""


class EquityPoint(BaseModel):
    date: str
    equity: float
    cash: float
    position_value: float
    drawdown_pct: float
    benchmark_equity: Optional[float] = None


class PerformanceMetrics(BaseModel):
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    avg_trade_return_pct: float
    benchmark_return_pct: Optional[float] = None


class BacktestResult(BaseModel):
    strategy_name: str
    symbol: str
    start_date: str
    end_date: str
    timeframe: str = "1d"
    metrics: PerformanceMetrics
    equity_curve: list[EquityPoint]
    trades: list[TradeRecord]
    parameters: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class OptionGreeks(BaseModel):
    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float   # per 1% IV change
    rho: float


class OptionLegSpec(BaseModel):
    """Specification for a single option leg in a what-if or strategy simulation."""

    option_type: OptionType
    side: OptionSide
    strike: float = Field(..., gt=0)
    expiry_days: int = Field(default=30, ge=1, le=730)
    contracts: int = Field(default=1, ge=1)
    implied_volatility: Optional[float] = Field(default=None, gt=0.01, le=5.0)


class OptionTimelinePoint(BaseModel):
    date: str
    underlying_price: float
    days_to_expiry: int
    position_value: float
    unrealized_pnl: float
    return_pct: float
    net_delta: float
    net_gamma: float
    net_theta: float
    net_vega: float


class WhatIfOptionResult(BaseModel):
    symbol: str
    strategy_label: str
    entry_date: str
    exit_date: str
    entry_underlying_price: float
    exit_underlying_price: float
    initial_debit_or_credit: float  # positive = debit paid, negative = credit received
    final_value: float
    realized_pnl: float
    return_pct: float
    max_profit_seen: float
    max_loss_seen: float
    exit_reason: str
    legs: list[OptionLegSpec]
    timeline: list[OptionTimelinePoint]
    payoff_curve: list[dict[str, float]]


class WhatIfEquityResult(BaseModel):
    symbol: str
    entry_date: str
    exit_date: str
    side: str
    shares: float
    entry_price: float
    exit_price: float
    initial_cost: float
    final_value: float
    realized_pnl: float
    return_pct: float
    max_gain_pct: float
    max_drawdown_pct: float
    exit_reason: str
    timeline: list[dict[str, Any]]


class AnalystReport(BaseModel):
    role: str
    stance: SignalAction
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    key_metrics: dict[str, Any] = Field(default_factory=dict)


class AICommitteeDecision(BaseModel):
    symbol: str
    as_of_date: str
    provider: str
    analysts: list[AnalystReport]
    bull_case: str
    bear_case: str
    final_action: SignalAction
    confidence: float
    recommended_position_pct: float
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None
    risk_manager_verdict: str
    rationale: str
