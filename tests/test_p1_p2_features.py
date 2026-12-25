"""Tests for P1 & P2 features: Portfolio Rotation, 2D Options Heatmap, Recurring Options,
Walk-Forward Optimization, SQLite Experiment Journal, and Custom NL Strategy Builder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from trading_platform.api.main import app
from trading_platform.engine import (
    run_backtest,
    run_portfolio_backtest,
    run_recurring_options_backtest,
    run_walk_forward_sweep,
)
from trading_platform.options import build_option_structure, generate_options_heatmap
from trading_platform.storage import ExperimentJournal
from trading_platform.strategies.custom_rules import (
    CustomRuleStrategy,
    parse_natural_language_rule,
)


def _synthetic_bars(n_days: int = 160, start: float = 100.0, drift: float = 0.2, phase: float = 0.0) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    t = np.arange(n_days, dtype=float)
    close = np.maximum(10.0, start + drift * t + 7.0 * np.sin(t / 8.0 + phase))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.015,
            "low": close * 0.985,
            "close": close,
            "volume": np.full(n_days, 1_000_000.0),
        },
        index=dates,
    )


def test_p1_portfolio_rotation_and_correlation():
    bars_map = {
        "SPY": _synthetic_bars(120, start=450.0, drift=0.30, phase=0.0),
        "QQQ": _synthetic_bars(120, start=400.0, drift=0.55, phase=0.5),
        "TLT": _synthetic_bars(120, start=95.0, drift=-0.05, phase=2.0),
        "GLD": _synthetic_bars(120, start=190.0, drift=0.25, phase=1.0),
    }
    for mode in ["momentum_rotation", "equal_weight", "inverse_volatility"]:
        res = run_portfolio_backtest(
            symbols=list(bars_map.keys()),
            start_date="2024-01-02",
            end_date="2024-06-18",
            mode=mode,  # type: ignore[arg-type]
            top_n=2,
            rebalance_every_n_days=21,
            lookback_days=20,
            bars_by_symbol=bars_map,
        )
        assert len(res.equity_curve) == 120
        assert res.metrics.final_equity > 0
        assert len(res.correlation_matrix) == 4
        assert res.correlation_matrix["SPY"]["SPY"] == pytest.approx(1.0, abs=1e-3)


def test_p1_options_2d_heatmap_with_iv_crush():
    _, legs = build_option_structure("long_straddle", spot_price=200.0, expiry_days=30, implied_volatility=0.50)
    hm_flat = generate_options_heatmap(legs=legs, spot=200.0, entry_iv=0.50, iv_shift_pct=0.0)
    hm_crush = generate_options_heatmap(legs=legs, spot=200.0, entry_iv=0.50, iv_shift_pct=-0.40)

    assert len(hm_crush.pnl_matrix) == len(hm_crush.prices)
    assert len(hm_crush.pnl_matrix[0]) == len(hm_crush.days_elapsed)
    # At ATM (middle price index) on Day 0, a 40% IV crush must lose money on a Long Straddle
    mid_idx = len(hm_crush.prices) // 2
    assert hm_crush.pnl_matrix[mid_idx][0] < hm_flat.pnl_matrix[mid_idx][0]
    assert hm_crush.pnl_matrix[mid_idx][0] < 0


@pytest.mark.parametrize(
    "strategy_type", ["wheel", "covered_call", "iron_condor", "cash_secured_put", "bull_call_spread"]
)
def test_p1_recurring_options_backtester(strategy_type: str):
    bars = _synthetic_bars(150, start=150.0, drift=0.10)
    res = run_recurring_options_backtest(
        symbol="TEST",
        strategy_type=strategy_type,  # type: ignore[arg-type]
        start_date="2024-01-02",
        end_date="2024-07-30",
        initial_capital=100_000.0,
        dte=20,
        bars=bars,
    )
    assert res.strategy_name == f"recurring_{strategy_type}"
    assert len(res.equity_curve) == len(bars)
    assert res.metrics.total_trades >= 2
    assert res.metrics.final_equity > 0


def test_p2_walk_forward_optimizer():
    bars = _synthetic_bars(160, start=100.0, drift=0.20)
    wf = run_walk_forward_sweep(
        symbol="TEST",
        strategy_id="sma_crossover",
        param_grid={"fast_window": [5, 10], "slow_window": [20, 30]},
        start_date="2024-01-02",
        end_date="2024-08-12",
        train_ratio=0.70,
        bars=bars,
    )
    assert len(wf.trials) == 4
    assert "fast_window" in wf.best_params and "slow_window" in wf.best_params
    assert wf.train_end < wf.test_start


def test_p2_sqlite_experiment_journal(tmp_path):
    db_file = tmp_path / "test_journal.db"
    journal = ExperimentJournal(db_path=db_file)

    id1 = journal.log_experiment(
        run_type="strategy_backtest",
        symbol="AAPL",
        strategy_name="sma_crossover",
        start_date="2024-01-01",
        end_date="2025-01-01",
        total_return_pct=18.5,
        sharpe_ratio=1.45,
        max_drawdown_pct=6.2,
        total_trades=12,
    )
    id2 = journal.log_experiment(
        run_type="portfolio",
        symbol="SPY,QQQ",
        strategy_name="momentum_rotation",
        start_date="2024-01-01",
        end_date="2025-01-01",
        total_return_pct=24.2,
        sharpe_ratio=1.92,
        max_drawdown_pct=5.1,
        total_trades=8,
    )
    assert id1 > 0 and id2 > id1

    lb = journal.get_leaderboard(sort_by="sharpe_ratio")
    assert len(lb) == 2
    assert lb[0]["strategy_name"] == "momentum_rotation"
    assert journal.delete_experiment(id1) is True
    assert len(journal.list_experiments()) == 1


def test_p2_custom_natural_language_rule_builder():
    spec = parse_natural_language_rule(
        "Buy when RSI < 45 and price > 20 SMA, exit when RSI > 65, take profit 12%, stop loss 5%",
        name="my_rsi_trend",
    )
    assert len(spec.entry_conditions) == 2
    assert len(spec.exit_conditions) == 1
    assert spec.take_profit_pct == pytest.approx(0.12)
    assert spec.stop_loss_pct == pytest.approx(0.05)

    bars = _synthetic_bars(120, start=100.0, drift=0.25)
    res = run_backtest(
        symbol="TEST",
        strategy=CustomRuleStrategy(spec),
        start_date="2024-01-02",
        end_date="2024-06-18",
        bars=bars,
    )
    assert res.strategy_name == "my_rsi_trend"
    assert len(res.equity_curve) == 120


def test_p1_p2_fastapi_heatmap_and_journal_endpoints():
    client = TestClient(app)
    hm_resp = client.post(
        "/options/heatmap",
        json={
            "preset": "iron_condor",
            "spot_price": 200.0,
            "expiry_days": 30,
            "entry_iv": 0.35,
            "iv_shift_pct": -0.25,
        },
    )
    assert hm_resp.status_code == 200
    data = hm_resp.json()
    assert len(data["pnl_matrix"]) > 0

    lb_resp = client.get("/journal/leaderboard")
    assert lb_resp.status_code == 200


def test_cli_subcommands_parse_and_skill_file_valid():
    from pathlib import Path

    from trading_platform.cli import build_parser

    parser = build_parser()
    for argv in [
        ["backtest", "--symbol", "AAPL"],
        ["compare", "--symbol", "AAPL"],
        ["portfolio", "--symbols", "SPY", "QQQ", "--mode", "momentum_rotation"],
        ["what-if-equity", "--symbol", "NVDA"],
        ["what-if-options", "--symbol", "AAPL", "--preset", "iron_condor"],
        ["options-heatmap", "--spot", "220", "--iv-shift", "-0.30"],
        ["options-backtest", "--symbol", "SPY", "--strategy-type", "wheel"],
        ["walk-forward", "--symbol", "AAPL", "--strategy", "sma_crossover"],
        ["custom-rule", "--symbol", "MSFT", "--rule", "Buy when RSI < 35"],
        ["ai-committee", "--symbol", "NVDA"],
        ["leaderboard", "--sort-by", "sharpe_ratio"],
    ]:
        parsed = parser.parse_args(argv)
        assert parsed.command == argv[0]

    root_skill = Path("SKILL.md").read_text(encoding="utf-8")
    agent_skill = Path(".agents/skills/ai-trading-platform/SKILL.md").read_text(encoding="utf-8")
    assert root_skill == agent_skill
    assert root_skill.startswith("---\nname: ai-trading-platform\n")
