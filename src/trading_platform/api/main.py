"""FastAPI REST API exposing backtesting, what-if options/equities, AI committee, and Alpaca paper."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from trading_platform.config import get_settings
from trading_platform.data import get_data_provider
from trading_platform.engine import (
    compare_strategies,
    run_backtest,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.execution import AlpacaPaperBroker
from trading_platform.indicators import compute_indicators
from trading_platform.options.structures import OptionStructurePreset
from trading_platform.risk import RiskConfig
from trading_platform.strategies import list_strategies
from trading_platform.strategies.ai_committee import run_ai_committee

app = FastAPI(
    title="AI Paper Trading & Strategy Simulation Platform",
    version="0.1.0",
    description="Paper-money-only backtesting, options what-if simulation, multi-agent AI committee, and Alpaca paper trading.",
)


class BacktestRequest(BaseModel):
    symbol: str = "AAPL"
    strategy: str = "sma_crossover"
    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"
    initial_capital: float = Field(default=100_000.0, gt=0)
    timeframe: str = "1d"
    max_position_pct: float = Field(default=0.25, gt=0, le=1.0)
    stop_loss_pct: float = Field(default=0.08, ge=0, le=1.0)
    take_profit_pct: float = Field(default=0.20, ge=0, le=5.0)
    strategy_params: dict[str, Any] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    symbol: str = "AAPL"
    strategies: list[str] = Field(
        default_factory=lambda: [
            "sma_crossover",
            "rsi_mean_reversion",
            "macd_momentum",
            "ai_committee",
            "buy_and_hold",
        ]
    )
    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"
    initial_capital: float = Field(default=100_000.0, gt=0)


class WhatIfEquityRequest(BaseModel):
    symbol: str = "NVDA"
    start_date: str = "2024-06-01"
    end_date: str = "2024-12-31"
    shares: float = Field(default=100.0, gt=0)
    side: str = "LONG"
    stop_loss_pct: Optional[float] = 0.08
    take_profit_pct: Optional[float] = 0.25


class WhatIfOptionsRequest(BaseModel):
    symbol: str = "AAPL"
    start_date: str = "2024-09-01"
    end_date: str = "2024-11-01"
    preset: OptionStructurePreset = "bull_call_spread"
    expiry_days: int = Field(default=30, ge=1, le=365)
    contracts: int = Field(default=1, ge=1, le=100)
    implied_volatility: Optional[float] = None
    width_pct: float = Field(default=0.05, gt=0.01, le=0.30)
    profit_target_pct: Optional[float] = 0.50
    stop_loss_pct: Optional[float] = 0.40


class AICommitteeRequest(BaseModel):
    symbol: str = "NVDA"
    start_date: str = "2024-06-01"
    end_date: str = "2025-01-01"
    provider: Optional[str] = None


class PaperOrderRequest(BaseModel):
    symbol: str
    qty: float = Field(gt=0)
    side: str = "buy"


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "paper_only": settings.paper_only,
        "alpaca_configured": settings.has_alpaca_credentials,
        "llm_provider": settings.llm_provider,
    }


@app.get("/strategies")
def get_strategies() -> list[dict[str, str]]:
    return list_strategies()


@app.post("/backtest")
def post_backtest(req: BacktestRequest):
    try:
        rc = RiskConfig(
            max_position_pct=req.max_position_pct,
            default_stop_loss_pct=req.stop_loss_pct,
            default_take_profit_pct=req.take_profit_pct,
        )
        return run_backtest(
            symbol=req.symbol,
            strategy=req.strategy,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_capital=req.initial_capital,
            timeframe=req.timeframe,
            risk_config=rc,
            strategy_params=req.strategy_params,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/compare")
def post_compare(req: CompareRequest):
    try:
        return compare_strategies(
            symbol=req.symbol,
            strategy_ids=req.strategies,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_capital=req.initial_capital,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/what-if/equity")
def post_what_if_equity(req: WhatIfEquityRequest):
    try:
        return simulate_what_if_equity(
            symbol=req.symbol,
            start_date=req.start_date,
            end_date=req.end_date,
            shares=req.shares,
            side=req.side,
            stop_loss_pct=req.stop_loss_pct,
            take_profit_pct=req.take_profit_pct,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/what-if/options")
def post_what_if_options(req: WhatIfOptionsRequest):
    try:
        return simulate_what_if_options(
            symbol=req.symbol,
            start_date=req.start_date,
            end_date=req.end_date,
            preset=req.preset,
            expiry_days=req.expiry_days,
            contracts=req.contracts,
            implied_volatility=req.implied_volatility,
            width_pct=req.width_pct,
            profit_target_pct=req.profit_target_pct,
            stop_loss_pct=req.stop_loss_pct,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ai-committee")
def post_ai_committee(req: AICommitteeRequest):
    try:
        provider = get_data_provider()
        bars = provider.get_historical_bars(
            symbol=req.symbol, start_date=req.start_date, end_date=req.end_date
        )
        df = compute_indicators(bars)
        fundamentals = provider.get_fundamentals(req.symbol)
        news = provider.get_recent_news(req.symbol)
        return run_ai_committee(
            symbol=req.symbol,
            history=df,
            fundamentals=fundamentals,
            news=news,
            provider=req.provider,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/paper/account")
def get_paper_account():
    try:
        return AlpacaPaperBroker().get_account_summary()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/paper/positions")
def get_paper_positions():
    try:
        return AlpacaPaperBroker().get_positions()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/paper/order")
def post_paper_order(req: PaperOrderRequest):
    try:
        return AlpacaPaperBroker().submit_paper_market_order(
            symbol=req.symbol, qty=req.qty, side=req.side
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
