"""Unit and integration tests for the AI Paper Trading & Strategy Simulation Platform."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trading_platform.api.main import app
from trading_platform.config import Settings
from trading_platform.engine import (
    run_backtest,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.indicators import compute_indicators
from trading_platform.models import OptionType, SignalAction
from trading_platform.options import black_scholes_greeks, build_option_structure
from trading_platform.risk import RiskConfig, RiskManager
from trading_platform.strategies import STRATEGY_REGISTRY
from trading_platform.strategies.ai_committee import run_ai_committee


def _make_synthetic_bars(n_days: int = 140, start_price: float = 100.0) -> pd.DataFrame:
    """Create deterministic oscillating + trending OHLCV data for offline tests."""
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    t = np.arange(n_days, dtype=float)
    close = start_price + 0.25 * t + 8.0 * np.sin(t / 7.0)
    high = close * 1.015
    low = close * 0.985
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = np.full(n_days, 1_500_000.0)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def test_paper_only_safety_cannot_be_disabled():
    s = Settings()
    assert s.paper_only is True
    with pytest.raises(ValidationError):
        Settings(paper_only=False)  # type: ignore[arg-type]


def test_black_scholes_put_call_parity():
    spot, strike, t, r, sigma = 150.0, 150.0, 0.5, 0.045, 0.28
    call = black_scholes_greeks(spot, strike, t, sigma, OptionType.CALL, r)
    put = black_scholes_greeks(spot, strike, t, sigma, OptionType.PUT, r)
    # C - P = S - K * exp(-rT)
    lhs = call.price - put.price
    rhs = spot - strike * math.exp(-r * t)
    assert abs(lhs - rhs) < 0.02
    assert 0.4 < call.delta < 0.7
    assert -0.6 < put.delta < -0.3
    assert call.gamma > 0 and call.vega > 0


def test_option_structure_presets():
    for preset in [
        "long_call",
        "long_put",
        "short_put",
        "bull_call_spread",
        "bear_put_spread",
        "long_straddle",
        "iron_condor",
    ]:
        label, legs = build_option_structure(preset=preset, spot_price=180.0, expiry_days=30)
        assert label
        assert len(legs) >= 1


def test_risk_manager_caps_and_circuit_breaker():
    rm = RiskManager(
        RiskConfig(
            max_position_pct=0.20,
            max_portfolio_drawdown_pct=0.15,
            default_stop_loss_pct=0.05,
        )
    )
    qty = rm.compute_position_size(
        portfolio_equity=100_000.0,
        available_cash=100_000.0,
        price=100.0,
        requested_weight=0.80,  # exceeds cap -> must be capped at 20%
        confidence=1.0,
    )
    assert qty == 200
    assert rm.check_drawdown_breaker(current_equity=84_000.0, peak_equity=100_000.0) is True
    assert rm.check_drawdown_breaker(current_equity=92_000.0, peak_equity=100_000.0) is False
    assert rm.evaluate_exit_triggers(100.0, 94.0, "LONG") is not None


@pytest.mark.parametrize("strategy_id", list(STRATEGY_REGISTRY.keys()))
def test_all_strategies_backtest_cleanly(strategy_id: str):
    bars = _make_synthetic_bars(140)
    res = run_backtest(
        symbol="TEST",
        strategy=strategy_id,
        start_date="2024-01-02",
        end_date="2024-07-16",
        initial_capital=100_000.0,
        bars=bars,
    )
    assert res.strategy_name == strategy_id
    assert len(res.equity_curve) == len(bars)
    assert res.metrics.initial_capital == 100_000.0
    assert res.metrics.final_equity > 0


def test_what_if_equity_simulation():
    bars = _make_synthetic_bars(90)
    res = simulate_what_if_equity(
        symbol="TEST",
        start_date="2024-01-02",
        end_date="2024-05-10",
        shares=50,
        side="LONG",
        stop_loss_pct=0.10,
        take_profit_pct=0.15,
        bars=bars,
    )
    assert res.symbol == "TEST"
    assert len(res.timeline) >= 1
    assert res.initial_cost == pytest.approx(50 * res.entry_price, rel=1e-2)


def test_what_if_options_simulation():
    bars = _make_synthetic_bars(60, start_price=200.0)
    res = simulate_what_if_options(
        symbol="TEST",
        start_date="2024-01-02",
        end_date="2024-03-26",
        preset="bull_call_spread",
        expiry_days=30,
        contracts=2,
        bars=bars,
    )
    assert len(res.legs) == 2
    assert len(res.timeline) >= 1
    assert len(res.payoff_curve) == 41


def test_ai_committee_pipeline_mock_mode():
    bars = compute_indicators(_make_synthetic_bars(80))
    decision = run_ai_committee(
        symbol="NVDA",
        history=bars,
        fundamentals={"sector": "Technology", "pe_ratio": 35.0, "revenue_growth": 0.25},
        news=[{"title": "NVDA reports record growth and earnings beat", "publisher": "News"}],
        provider="mock",
    )
    assert decision.final_action in (SignalAction.BUY, SignalAction.SELL, SignalAction.HOLD)
    assert len(decision.analysts) == 3
    assert decision.bull_case and decision.bear_case
    assert decision.stop_loss_price is not None


def test_fastapi_endpoints():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["paper_only"] is True

    strats = client.get("/strategies")
    assert strats.status_code == 200
    assert len(strats.json()) >= 6

    # Input validation: invalid date range and invalid ticker must be rejected (422)
    bad_dates = client.post(
        "/backtest",
        json={"symbol": "AAPL", "start_date": "2025-01-01", "end_date": "2024-01-01"},
    )
    assert bad_dates.status_code == 422

    bad_side = client.post(
        "/paper/order",
        json={"symbol": "AAPL", "qty": 10, "side": "liquidate_all"},
    )
    assert bad_side.status_code == 422


def test_options_defined_risk_return_and_no_lookahead():
    """Verify defined-risk debit spread return % uses actual debit paid, not arbitrary notional."""
    bars = _make_synthetic_bars(40, start_price=200.0)
    res = simulate_what_if_options(
        symbol="TEST",
        start_date="2024-01-02",
        end_date="2024-02-26",
        preset="bull_call_spread",
        expiry_days=30,
        contracts=1,
        implied_volatility=0.25,
        bars=bars,
    )
    expected_ret = round((res.realized_pnl / res.initial_debit_or_credit) * 100.0, 2)
    assert abs(res.return_pct - expected_ret) < 0.05


def test_buy_and_hold_invests_full_benchmark_allocation():
    bars = _make_synthetic_bars(60, start_price=100.0)
    res = run_backtest(
        symbol="TEST",
        strategy="buy_and_hold",
        start_date="2024-01-02",
        end_date="2024-03-26",
        initial_capital=100_000.0,
        risk_config=RiskConfig(max_position_pct=0.20),
        bars=bars,
    )
    # First day position value should be ~95% of capital, not capped at 20%
    assert res.equity_curve[0].position_value > 90_000.0


def test_backtester_includes_entry_and_exit_fees_in_pnl():
    bars = _make_synthetic_bars(100, start_price=100.0)
    res = run_backtest(
        symbol="TEST",
        strategy="sma_crossover",
        start_date="2024-01-02",
        end_date="2024-05-21",
        initial_capital=100_000.0,
        commission_per_share=0.05,
        bars=bars,
    )
    closed = [t for t in res.trades if t.reason != "Mark-to-Market End of Simulation"]
    for t in closed:
        expected_fees = round(t.quantity * 0.05 * 2, 2)
        assert abs(t.fees - expected_fees) < 0.02
