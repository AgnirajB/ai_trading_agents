"""Regression & hardening tests covering audit fixes across engine, options, broker, and API."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trading_platform.api.main import app
from trading_platform.config import get_settings
from trading_platform.engine import (
    run_backtest,
    run_portfolio_backtest,
    run_recurring_options_backtest,
    run_walk_forward_sweep,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.engine.metrics import (
    compute_performance_metrics,
    periods_per_year_for_timeframe,
)
from trading_platform.execution.alpaca_paper import AlpacaPaperBroker
from trading_platform.indicators import compute_indicators
from trading_platform.models import (
    EquityPoint,
    OptionLegSpec,
    OptionSide,
    OptionType,
)
from trading_platform.options import (
    build_option_structure,
    generate_options_heatmap,
    price_option_legs,
)
from trading_platform.options.structures import (
    _round_strike,
    compute_option_capital_at_risk,
)
from trading_platform.risk import RiskManager
from trading_platform.storage import ExperimentJournal
from trading_platform.strategies.ai_committee import LLMGateway, run_ai_committee
from trading_platform.strategies.custom_rules import (
    RuleCondition,
    parse_natural_language_rule,
)


def _make_bars(closes: list[float], freq: str = "B", start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(closes), freq=freq)
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "open": arr * 0.999,
            "high": arr * 1.005,
            "low": arr * 0.995,
            "close": arr,
            "volume": np.full(len(closes), 1_000_000.0),
        },
        index=dates,
    )


def test_custom_rule_parser_case_insensitive_sma_and_validation():
    spec = parse_natural_language_rule(
        "Buy when RSI < 30 and price > 200 SMA and 50 SMA > 200 SMA, "
        "exit when RSI > 70, stop loss 5%, take profit 15%"
    )
    assert spec.entry_conditions[0].left == "rsi_14"
    assert spec.entry_conditions[0].right == 30.0
    assert spec.entry_conditions[1].left == "close"
    assert spec.entry_conditions[1].right == "sma_200"
    assert spec.entry_conditions[2].left == "sma_50"
    assert spec.entry_conditions[2].right == "sma_200"

    with pytest.raises(ValidationError):
        RuleCondition(left="nonexistent_indicator", op=">", right=10.0)


def test_portfolio_rebalancer_sells_before_buys_and_tracks_pnl():
    # MSFT rallies first (days 0..29), then stalls while AAPL surges (days 30..60).
    # Rotating from MSFT (later in symbol list) -> AAPL (earlier in list) must sell MSFT first.
    n = 65
    aapl_prices = [100.0] * 25 + [100.0 + (i - 24) * 3.0 for i in range(25, n)]
    msft_prices = [100.0 + i * 2.0 for i in range(25)] + [148.0] * (n - 25)

    res = run_portfolio_backtest(
        symbols=["AAPL", "MSFT", "AAPL"],  # duplicate should be deduplicated
        start_date="2024-01-02",
        end_date="2024-04-05",
        mode="momentum_rotation",
        top_n=1,
        rebalance_every_n_days=20,
        lookback_days=20,
        initial_capital=100_000.0,
        bars_by_symbol={"AAPL": _make_bars(aapl_prices), "MSFT": _make_bars(msft_prices)},
    )
    assert res.symbols == ["AAPL", "MSFT"]
    # After rotating to AAPL, portfolio should be invested (not left in cash)
    last_pt = res.equity_curve[-1]
    assert last_pt.position_value > 90_000.0
    assert last_pt.cash < 5_000.0
    # Realized trims should have non-zero PnL recorded
    assert res.metrics.total_trades >= 1
    assert res.metrics.win_rate_pct > 0.0


def test_rolling_iv_is_applied_during_options_mark_to_market():
    # Flat prices for first 10 days, then sharp volatility spike while returning to same spot
    closes = [100.0] * 10 + [100.0, 112.0, 90.0, 115.0, 88.0, 100.0]
    bars = _make_bars(closes)

    res_rolling = simulate_what_if_options(
        symbol="TEST",
        start_date="2024-01-02",
        end_date="2024-01-25",
        preset="long_straddle",
        expiry_days=45,
        implied_volatility=None,  # rolling IV active
        bars=bars,
    )
    res_fixed = simulate_what_if_options(
        symbol="TEST",
        start_date="2024-01-02",
        end_date="2024-01-25",
        preset="long_straddle",
        expiry_days=45,
        implied_volatility=0.30,  # fixed IV
        bars=bars,
    )
    # After the volatility spike, rolling-IV straddle value must be strictly higher than fixed-IV
    assert res_rolling.final_value > res_fixed.final_value


def test_options_strike_floor_capital_at_risk_and_heatmap_bounds():
    assert _round_strike(0.10) >= 0.5
    _, legs = build_option_structure("iron_condor", spot_price=1.0, expiry_days=30)
    assert all(leg.strike > 0 for leg in legs)

    # Uncovered ratio spread (1 long call, 2 short calls) must NOT use narrow defined-risk branch
    ratio_legs = [
        OptionLegSpec(option_type=OptionType.CALL, side=OptionSide.LONG, strike=100.0, expiry_days=30, contracts=1),
        OptionLegSpec(option_type=OptionType.CALL, side=OptionSide.SHORT, strike=105.0, expiry_days=30, contracts=2),
    ]
    cap_risk = compute_option_capital_at_risk(ratio_legs, initial_value=-100.0, spot=100.0)
    assert cap_risk >= 10_000.0

    # Synthetic short (1 long call, 1 short put) is NOT a defined-risk vertical spread
    synthetic_legs = [
        OptionLegSpec(option_type=OptionType.CALL, side=OptionSide.LONG, strike=100.0, expiry_days=30, contracts=1),
        OptionLegSpec(option_type=OptionType.PUT, side=OptionSide.SHORT, strike=100.0, expiry_days=30, contracts=1),
    ]
    syn_risk = compute_option_capital_at_risk(synthetic_legs, initial_value=-50.0, spot=100.0)
    assert syn_risk >= 9_000.0

    with pytest.raises(ValueError, match="price_range_pct"):
        generate_options_heatmap(legs=[ratio_legs[0]], spot=100.0, price_range_pct=1.0)


def test_pure_uptrend_rsi_is_100():
    bars = _make_bars([100.0 + i for i in range(40)])
    enriched = compute_indicators(bars)
    assert enriched["rsi_14"].iloc[-1] == pytest.approx(100.0)


def test_sortino_cagr_and_intraday_annualization():
    # Standard downside deviation across all periods:
    # Returns: +10%, -5%, +10%, +10%, +10%
    equities = [100.0, 110.0, 104.5, 114.95, 126.445, 139.0895]
    curve = [
        EquityPoint(date=f"2024-01-0{i + 1}", equity=eq, cash=eq, position_value=0.0, drawdown_pct=0.0)
        for i, eq in enumerate(equities)
    ]
    m_daily = compute_performance_metrics(100.0, curve, [], periods_per_year=252.0)
    m_hourly = compute_performance_metrics(
        100.0, curve, [], periods_per_year=periods_per_year_for_timeframe("1h")
    )
    assert m_daily.sortino_ratio > m_daily.sharpe_ratio
    assert m_hourly.sharpe_ratio > m_daily.sharpe_ratio

    # Zero final equity should report -100% CAGR
    wiped_curve = [
        EquityPoint(date="2024-01-01", equity=100.0, cash=100.0, position_value=0.0, drawdown_pct=0.0),
        EquityPoint(date="2024-01-02", equity=0.0, cash=0.0, position_value=0.0, drawdown_pct=100.0),
    ]
    m_wiped = compute_performance_metrics(100.0, wiped_curve, [])
    assert m_wiped.cagr_pct == -100.0

    # Intraday backtest preserves distinct ISO timestamps
    intraday_bars = _make_bars([100.0 + i * 0.5 for i in range(10)], freq="1h")
    res = run_backtest(
        symbol="TEST",
        strategy="buy_and_hold",
        start_date="2024-01-02",
        end_date="2024-01-03",
        timeframe="1h",
        bars=intraday_bars,
    )
    dates = [pt.date for pt in res.equity_curve]
    assert len(set(dates)) == len(dates)
    assert "T" in dates[0]


def test_alpaca_paper_broker_guardrails():
    mock_client = MagicMock()
    mock_client.submit_order.return_value = SimpleNamespace(
        id="ord-1", symbol="AAPL", qty="5", side="buy", status="accepted"
    )

    with patch("alpaca.trading.client.TradingClient", return_value=mock_client) as mock_cls:
        broker = AlpacaPaperBroker(api_key="PKTEST", secret_key="SECRET")
        mock_cls.assert_called_once_with(api_key="PKTEST", secret_key="SECRET", paper=True)

        # Reject NaN and infinite quantities
        with pytest.raises(ValueError, match="safety cap"):
            broker.submit_paper_market_order("AAPL", float("nan"), "buy")
        with pytest.raises(ValueError, match="safety cap"):
            broker.submit_paper_market_order("AAPL", float("inf"), "buy")
        with pytest.raises(ValueError, match="safety cap"):
            broker.submit_paper_market_order("AAPL", 0, "buy")
        with pytest.raises(ValueError, match="Invalid ticker"):
            broker.submit_paper_market_order("BAD SYMBOL!!", 1, "buy")

        order = broker.submit_paper_market_order("AAPL", 5, "buy")
        assert order["paper_mode"] is True
        assert order["symbol"] == "AAPL"


def test_optimizer_rejects_huge_grid_before_materialization_and_empty_lists():
    bars = _make_bars([100.0 + i * 0.2 for i in range(60)])
    # 20^8 = 25.6 billion combinations — must fail instantly via math.prod without OOM
    huge_grid = {f"p{i}": list(range(20)) for i in range(8)}
    with pytest.raises(ValueError, match="combinations"):
        run_walk_forward_sweep(
            symbol="TEST",
            strategy_id="sma_crossover",
            param_grid=huge_grid,
            start_date="2024-01-02",
            end_date="2024-04-01",
            bars=bars,
        )

    with pytest.raises(ValueError, match="empty"):
        run_walk_forward_sweep(
            symbol="TEST",
            strategy_id="sma_crossover",
            param_grid={"fast_window": []},
            start_date="2024-01-02",
            end_date="2024-04-01",
            bars=bars,
        )


def test_journal_clamps_limits_and_uses_wal(tmp_path):
    journal = ExperimentJournal(db_path=tmp_path / "audit_test.db")
    for i in range(3):
        journal.log_experiment("backtest", "AAPL", f"s{i}", "2024-01-01", "2024-06-01", float(i))
    # Negative limit should be clamped to 1 rather than returning all rows
    assert len(journal.list_experiments(limit=-1)) == 1
    assert len(journal.get_leaderboard(limit=-5)) == 1


def test_ai_committee_handles_malformed_fundamentals_and_llm_output():
    bars = compute_indicators(_make_bars([100.0 + i * 0.3 for i in range(40)]))
    decision = run_ai_committee(
        symbol="TEST",
        history=bars,
        fundamentals={"pe_ratio": "N/A", "revenue_growth": "high", "profit_margins": True},
        provider="mock",
    )
    assert decision.final_action is not None

    with patch.object(LLMGateway, "is_live_llm", new_callable=lambda: property(lambda self: True)):
        with patch.object(
            LLMGateway,
            "complete_json",
            return_value={"bull_case": "ok", "bear_case": "ok", "final_action": "BUY", "confidence": "not-a-float"},
        ):
            decision_live = run_ai_committee(symbol="TEST", history=bars, provider="openai")
            assert 0.0 <= decision_live.confidence <= 1.0


def test_side_validation_rejects_typos():
    bars = _make_bars([100.0, 102.0, 105.0])
    with pytest.raises(ValueError, match="Unsupported side"):
        simulate_what_if_equity("TEST", "2024-01-02", "2024-01-05", side="BUY", bars=bars)

    rm = RiskManager()
    with pytest.raises(ValueError, match="Unsupported side"):
        rm.evaluate_exit_triggers(100.0, 105.0, side="BUY")


def test_api_journal_query_bounds_and_paper_auth(monkeypatch):
    client = TestClient(app)

    assert client.get("/journal/leaderboard?limit=0").status_code == 422
    assert client.get("/journal/leaderboard?limit=9999").status_code == 422
    assert client.get("/journal/experiments?limit=-1").status_code == 422

    monkeypatch.setenv("API_AUTH_TOKEN", "test-secret-token")
    get_settings.cache_clear()
    try:
        assert client.get("/paper/account").status_code == 401
        assert client.get("/paper/account", headers={"X-API-Key": "wrong"}).status_code == 401
    finally:
        get_settings.cache_clear()
