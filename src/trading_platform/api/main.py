"""FastAPI REST API exposing backtesting, what-if options/equities, AI committee, and Alpaca paper."""

from __future__ import annotations

import hmac
import re
from datetime import date
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field, field_validator, model_validator

from trading_platform.config import get_settings
from trading_platform.data import get_data_provider
from trading_platform.engine import (
    compare_strategies,
    run_backtest,
    run_portfolio_backtest,
    run_recurring_options_backtest,
    run_walk_forward_sweep,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.engine.optimizer import OptimizeMetric
from trading_platform.engine.options_backtester import RecurringOptionStrategy
from trading_platform.engine.portfolio import PortfolioMode
from trading_platform.execution import AlpacaPaperBroker
from trading_platform.indicators import compute_indicators
from trading_platform.options import build_option_structure, generate_options_heatmap
from trading_platform.options.structures import OptionStructurePreset
from trading_platform.risk import RiskConfig
from trading_platform.storage import ExperimentJournal
from trading_platform.strategies import list_strategies
from trading_platform.strategies.ai_committee import run_ai_committee
from trading_platform.strategies.custom_rules import (
    CustomRuleStrategy,
    parse_natural_language_rule,
)

_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^]{1,21}$")

app = FastAPI(
    title="AI Paper Trading & Strategy Simulation Platform",
    version="0.1.1",
    description="Paper-money-only backtesting, options what-if simulation, multi-agent AI committee, and Alpaca paper trading.",
)


def _require_paper_api_auth(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Enforce constant-time X-API-Key authentication when API_AUTH_TOKEN is configured."""
    token = get_settings().api_auth_token.strip()
    if token and not hmac.compare_digest(x_api_key or "", token):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def _validate_symbol(v: str) -> str:
    clean = v.strip().upper()
    if not _TICKER_RE.match(clean):
        raise ValueError(f"Invalid symbol format: '{v}'")
    return clean


def _validate_date_range(start_date: str, end_date: str) -> None:
    try:
        s = date.fromisoformat(start_date)
        e = date.fromisoformat(end_date)
    except ValueError as exc:
        raise ValueError("Dates must be valid ISO format YYYY-MM-DD.") from exc
    if s >= e:
        raise ValueError("start_date must be strictly earlier than end_date.")


class _DateRangeSymbolRequest(BaseModel):
    symbol: str = "AAPL"
    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"

    @field_validator("symbol")
    @classmethod
    def check_symbol(cls, v: str) -> str:
        return _validate_symbol(v)

    @model_validator(mode="after")
    def check_dates(self):
        _validate_date_range(self.start_date, self.end_date)
        return self


class BacktestRequest(_DateRangeSymbolRequest):
    strategy: str = "sma_crossover"
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)
    timeframe: Literal["1d", "1h", "15m", "5m", "1wk"] = "1d"
    max_position_pct: float = Field(default=0.25, gt=0, le=1.0)
    stop_loss_pct: float = Field(default=0.08, ge=0, le=1.0)
    take_profit_pct: float = Field(default=0.20, ge=0, le=5.0)
    strategy_params: dict[str, Any] = Field(default_factory=dict)


class CompareRequest(_DateRangeSymbolRequest):
    strategies: list[str] = Field(
        default_factory=lambda: [
            "sma_crossover",
            "rsi_mean_reversion",
            "macd_momentum",
            "ai_committee",
            "buy_and_hold",
        ],
        min_length=1,
        max_length=10,
    )
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)


class WhatIfEquityRequest(_DateRangeSymbolRequest):
    symbol: str = "NVDA"
    start_date: str = "2024-06-01"
    end_date: str = "2024-12-31"
    shares: float = Field(default=100.0, gt=0, le=1_000_000.0)
    side: Literal["LONG", "SHORT"] = "LONG"
    stop_loss_pct: Optional[float] = Field(default=0.08, ge=0, le=1.0)
    take_profit_pct: Optional[float] = Field(default=0.25, ge=0, le=10.0)


class WhatIfOptionsRequest(_DateRangeSymbolRequest):
    symbol: str = "AAPL"
    start_date: str = "2024-09-01"
    end_date: str = "2024-11-01"
    preset: OptionStructurePreset = "bull_call_spread"
    expiry_days: int = Field(default=30, ge=1, le=365)
    contracts: int = Field(default=1, ge=1, le=100)
    implied_volatility: Optional[float] = Field(default=None, gt=0.01, le=5.0)
    width_pct: float = Field(default=0.05, gt=0.01, le=0.30)
    profit_target_pct: Optional[float] = Field(default=0.50, ge=0, le=10.0)
    stop_loss_pct: Optional[float] = Field(default=0.40, ge=0, le=1.0)


class AICommitteeRequest(_DateRangeSymbolRequest):
    symbol: str = "NVDA"
    start_date: str = "2024-06-01"
    end_date: str = "2025-01-01"
    provider: Optional[Literal["mock", "gemini", "openai", "anthropic", "ollama"]] = None


class PaperOrderRequest(BaseModel):
    symbol: str
    qty: float = Field(gt=0, le=10_000.0)
    side: Literal["buy", "sell"] = "buy"

    @field_validator("symbol")
    @classmethod
    def check_symbol(cls, v: str) -> str:
        return _validate_symbol(v)


class PortfolioBacktestRequest(BaseModel):
    symbols: list[str] = Field(
        default_factory=lambda: ["SPY", "QQQ", "TLT", "GLD"], min_length=2, max_length=20
    )
    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"
    mode: PortfolioMode = "momentum_rotation"
    top_n: int = Field(default=2, ge=1, le=20)
    rebalance_every_n_days: int = Field(default=21, ge=1, le=252)
    lookback_days: int = Field(default=63, ge=5, le=252)
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)

    @field_validator("symbols")
    @classmethod
    def check_symbols(cls, v: list[str]) -> list[str]:
        return [_validate_symbol(s) for s in v]

    @model_validator(mode="after")
    def check_dates(self):
        _validate_date_range(self.start_date, self.end_date)
        return self


class OptionsHeatmapRequest(BaseModel):
    preset: OptionStructurePreset = "iron_condor"
    spot_price: float = Field(gt=0, le=100_000.0)
    expiry_days: int = Field(default=30, ge=1, le=365)
    contracts: int = Field(default=1, ge=1, le=100)
    entry_iv: float = Field(default=0.35, gt=0.01, le=5.0)
    iv_shift_pct: float = Field(default=-0.25, ge=-0.90, le=3.0)
    width_pct: float = Field(default=0.05, gt=0.01, le=0.30)


class RecurringOptionsRequest(_DateRangeSymbolRequest):
    strategy_type: RecurringOptionStrategy = "iron_condor"
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)
    dte: int = Field(default=30, ge=5, le=180)
    contracts: int = Field(default=1, ge=1, le=50)
    width_pct: float = Field(default=0.05, gt=0.01, le=0.30)
    profit_target_pct: float = Field(default=0.50, ge=0.0, le=5.0)
    stop_loss_pct: float = Field(default=1.00, ge=0.0, le=5.0)


class WalkForwardRequest(_DateRangeSymbolRequest):
    strategy_id: str = "sma_crossover"
    param_grid: dict[str, list[Any]] = Field(
        default_factory=lambda: {"fast_window": [5, 10, 20], "slow_window": [30, 50]}
    )
    train_ratio: float = Field(default=0.70, ge=0.30, le=0.90)
    metric: OptimizeMetric = "sharpe_ratio"
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)


class CustomRuleBacktestRequest(_DateRangeSymbolRequest):
    rule_text: str = Field(
        default="Buy when RSI < 35 and price > 50 SMA, exit when RSI > 70, take profit 15%, stop loss 5%",
        min_length=5,
        max_length=500,
    )
    strategy_name: str = "custom_nl_strategy"
    initial_capital: float = Field(default=100_000.0, gt=0, le=100_000_000.0)


def _safe_http_error(exc: Exception) -> HTTPException:
    """Return user-safe ValueError messages without leaking upstream secrets or tracebacks."""
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(
        status_code=500,
        detail="Simulation or broker request failed. Check server logs and configuration.",
    )


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "paper_only": settings.paper_only,
        "alpaca_configured": settings.has_alpaca_credentials,
        "llm_provider": settings.llm_provider,
        "api_auth_enabled": bool(settings.api_auth_token.strip()),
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
        raise _safe_http_error(exc) from exc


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
        raise _safe_http_error(exc) from exc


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
        raise _safe_http_error(exc) from exc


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
        raise _safe_http_error(exc) from exc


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
        raise _safe_http_error(exc) from exc


@app.get("/paper/account", dependencies=[Depends(_require_paper_api_auth)])
def get_paper_account():
    try:
        return AlpacaPaperBroker().get_account_summary()
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.get("/paper/positions", dependencies=[Depends(_require_paper_api_auth)])
def get_paper_positions():
    try:
        return AlpacaPaperBroker().get_positions()
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/paper/order", dependencies=[Depends(_require_paper_api_auth)])
def post_paper_order(req: PaperOrderRequest):
    try:
        return AlpacaPaperBroker().submit_paper_market_order(
            symbol=req.symbol, qty=req.qty, side=req.side
        )
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/portfolio/backtest")
def post_portfolio_backtest(req: PortfolioBacktestRequest):
    try:
        res = run_portfolio_backtest(
            symbols=req.symbols,
            start_date=req.start_date,
            end_date=req.end_date,
            mode=req.mode,
            top_n=req.top_n,
            rebalance_every_n_days=req.rebalance_every_n_days,
            lookback_days=req.lookback_days,
            initial_capital=req.initial_capital,
        )
        ExperimentJournal().log_experiment(
            run_type="portfolio",
            symbol=",".join(req.symbols),
            strategy_name=req.mode,
            start_date=res.start_date,
            end_date=res.end_date,
            total_return_pct=res.metrics.total_return_pct,
            sharpe_ratio=res.metrics.sharpe_ratio,
            max_drawdown_pct=res.metrics.max_drawdown_pct,
            total_trades=res.metrics.total_trades,
            payload={"symbols": req.symbols, "top_n": req.top_n},
        )
        return res
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/options/heatmap")
def post_options_heatmap(req: OptionsHeatmapRequest):
    try:
        _, legs = build_option_structure(
            preset=req.preset,
            spot_price=req.spot_price,
            expiry_days=req.expiry_days,
            contracts=req.contracts,
            implied_volatility=req.entry_iv,
            width_pct=req.width_pct,
        )
        return generate_options_heatmap(
            legs=legs,
            spot=req.spot_price,
            entry_iv=req.entry_iv,
            iv_shift_pct=req.iv_shift_pct,
        )
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/options/backtest")
def post_options_backtest(req: RecurringOptionsRequest):
    try:
        res = run_recurring_options_backtest(
            symbol=req.symbol,
            strategy_type=req.strategy_type,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_capital=req.initial_capital,
            dte=req.dte,
            contracts=req.contracts,
            width_pct=req.width_pct,
            profit_target_pct=req.profit_target_pct,
            stop_loss_pct=req.stop_loss_pct,
        )
        ExperimentJournal().log_experiment(
            run_type="recurring_options",
            symbol=req.symbol,
            strategy_name=res.strategy_name,
            start_date=res.start_date,
            end_date=res.end_date,
            total_return_pct=res.metrics.total_return_pct,
            sharpe_ratio=res.metrics.sharpe_ratio,
            max_drawdown_pct=res.metrics.max_drawdown_pct,
            total_trades=res.metrics.total_trades,
            payload=res.parameters,
        )
        return res
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/optimize/walk-forward")
def post_walk_forward(req: WalkForwardRequest):
    try:
        return run_walk_forward_sweep(
            symbol=req.symbol,
            strategy_id=req.strategy_id,
            param_grid=req.param_grid,
            start_date=req.start_date,
            end_date=req.end_date,
            train_ratio=req.train_ratio,
            initial_capital=req.initial_capital,
            metric=req.metric,
        )
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.post("/strategies/custom-rule")
def post_custom_rule_backtest(req: CustomRuleBacktestRequest):
    try:
        spec = parse_natural_language_rule(req.rule_text, name=req.strategy_name)
        strat = CustomRuleStrategy(spec)
        res = run_backtest(
            symbol=req.symbol,
            strategy=strat,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_capital=req.initial_capital,
        )
        ExperimentJournal().log_experiment(
            run_type="custom_rule",
            symbol=req.symbol,
            strategy_name=spec.name,
            start_date=res.start_date,
            end_date=res.end_date,
            total_return_pct=res.metrics.total_return_pct,
            sharpe_ratio=res.metrics.sharpe_ratio,
            max_drawdown_pct=res.metrics.max_drawdown_pct,
            total_trades=res.metrics.total_trades,
            payload={"rule_text": req.rule_text},
        )
        return {"parsed_spec": spec, "backtest": res}
    except Exception as exc:
        raise _safe_http_error(exc) from exc


@app.get("/journal/leaderboard")
def get_journal_leaderboard(
    sort_by: str = "sharpe_ratio",
    limit: int = Query(default=20, ge=1, le=500),
):
    return ExperimentJournal().get_leaderboard(sort_by=sort_by, limit=limit)


@app.get("/journal/experiments")
def get_journal_experiments(
    limit: int = Query(default=50, ge=1, le=500),
    run_type: Optional[str] = None,
):
    return ExperimentJournal().list_experiments(limit=limit, run_type=run_type)
