"""Command-line interface for backtesting, portfolio rotation, options lab, walk-forward, custom rules, and AI committee."""

from __future__ import annotations

import argparse
import json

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
from trading_platform.indicators import compute_indicators
from trading_platform.options import build_option_structure, generate_options_heatmap
from trading_platform.storage import ExperimentJournal
from trading_platform.strategies.ai_committee import run_ai_committee
from trading_platform.strategies.custom_rules import (
    CustomRuleStrategy,
    parse_natural_language_rule,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Paper Trading & Strategy Simulation Platform CLI (Paper Money Only)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Backtest
    bt = sub.add_parser("backtest", help="Run a single strategy historical backtest")
    bt.add_argument("--symbol", default="AAPL")
    bt.add_argument("--strategy", default="sma_crossover")
    bt.add_argument("--start", default="2024-01-01")
    bt.add_argument("--end", default="2025-01-01")
    bt.add_argument("--capital", type=float, default=100_000.0)

    # Compare
    cmp_p = sub.add_parser("compare", help="Compare multiple strategies over a time interval")
    cmp_p.add_argument("--symbol", default="AAPL")
    cmp_p.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "sma_crossover",
            "rsi_mean_reversion",
            "macd_momentum",
            "ai_committee",
            "buy_and_hold",
        ],
    )
    cmp_p.add_argument("--start", default="2024-01-01")
    cmp_p.add_argument("--end", default="2025-01-01")
    cmp_p.add_argument("--capital", type=float, default=100_000.0)

    # Portfolio rotation
    pf = sub.add_parser("portfolio", help="Backtest multi-ticker portfolio rotation and correlation")
    pf.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "TLT", "GLD"])
    pf.add_argument(
        "--mode",
        choices=["momentum_rotation", "equal_weight", "inverse_volatility"],
        default="momentum_rotation",
    )
    pf.add_argument("--top-n", type=int, default=2)
    pf.add_argument("--rebalance-days", type=int, default=21)
    pf.add_argument("--lookback-days", type=int, default=63)
    pf.add_argument("--start", default="2024-01-01")
    pf.add_argument("--end", default="2025-01-01")
    pf.add_argument("--capital", type=float, default=100_000.0)

    # What-If Equity
    we = sub.add_parser("what-if-equity", help="Simulate a hypothetical stock trade over an interval")
    we.add_argument("--symbol", default="NVDA")
    we.add_argument("--start", default="2024-06-01")
    we.add_argument("--end", default="2024-12-31")
    we.add_argument("--shares", type=float, default=100.0)
    we.add_argument("--side", choices=["LONG", "SHORT"], default="LONG")
    we.add_argument("--stop-loss", type=float, default=0.08)
    we.add_argument("--take-profit", type=float, default=0.25)

    # What-If Options
    wo = sub.add_parser("what-if-options", help="Simulate an options strategy over an interval")
    wo.add_argument("--symbol", default="AAPL")
    wo.add_argument("--preset", default="bull_call_spread")
    wo.add_argument("--start", default="2024-09-01")
    wo.add_argument("--end", default="2024-11-01")
    wo.add_argument("--dte", type=int, default=30)
    wo.add_argument("--contracts", type=int, default=1)

    # Options 2D Heatmap
    hm = sub.add_parser("options-heatmap", help="Generate 2D Price x Time options PnL matrix with IV shift")
    hm.add_argument("--preset", default="iron_condor")
    hm.add_argument("--spot", type=float, required=True)
    hm.add_argument("--dte", type=int, default=30)
    hm.add_argument("--contracts", type=int, default=1)
    hm.add_argument("--entry-iv", type=float, default=0.35)
    hm.add_argument("--iv-shift", type=float, default=-0.25)
    hm.add_argument("--width-pct", type=float, default=0.05)

    # Recurring Options Backtest
    ro = sub.add_parser("options-backtest", help="Backtest recurring rolling options (wheel, iron_condor, covered_call)")
    ro.add_argument("--symbol", default="SPY")
    ro.add_argument(
        "--strategy-type",
        choices=["wheel", "covered_call", "iron_condor", "cash_secured_put", "bull_call_spread"],
        default="iron_condor",
    )
    ro.add_argument("--start", default="2024-01-01")
    ro.add_argument("--end", default="2025-01-01")
    ro.add_argument("--capital", type=float, default=100_000.0)
    ro.add_argument("--dte", type=int, default=30)
    ro.add_argument("--contracts", type=int, default=1)
    ro.add_argument("--profit-target", type=float, default=0.50)
    ro.add_argument("--stop-loss", type=float, default=1.00)

    # Walk-Forward Optimization
    wf = sub.add_parser("walk-forward", help="Run In-Sample vs Out-of-Sample parameter sweep")
    wf.add_argument("--symbol", default="AAPL")
    wf.add_argument("--strategy", choices=["sma_crossover", "rsi_mean_reversion"], default="sma_crossover")
    wf.add_argument("--start", default="2023-01-01")
    wf.add_argument("--end", default="2025-01-01")
    wf.add_argument("--train-ratio", type=float, default=0.70)
    wf.add_argument(
        "--metric",
        choices=["sharpe_ratio", "total_return_pct", "sortino_ratio", "profit_factor"],
        default="sharpe_ratio",
    )
    wf.add_argument("--capital", type=float, default=100_000.0)

    # Custom Natural-Language Rule Backtest
    cr = sub.add_parser("custom-rule", help="Compile and backtest a natural-language trading rule")
    cr.add_argument("--symbol", default="MSFT")
    cr.add_argument(
        "--rule",
        required=True,
        help='Plain-English rule, e.g. "Buy when RSI < 35 and price > 50 SMA, exit when RSI > 70, stop loss 6%, take profit 15%"',
    )
    cr.add_argument("--name", default="custom_nl_strategy")
    cr.add_argument("--start", default="2024-01-01")
    cr.add_argument("--end", default="2025-01-01")
    cr.add_argument("--capital", type=float, default=100_000.0)

    # AI Committee
    ai = sub.add_parser("ai-committee", help="Run the Multi-Agent AI Research Committee")
    ai.add_argument("--symbol", default="NVDA")
    ai.add_argument("--start", default="2024-06-01")
    ai.add_argument("--end", default="2025-01-01")
    ai.add_argument("--provider", default=None)

    # Experiment Journal Leaderboard
    lb = sub.add_parser("leaderboard", help="Show top logged experiments from SQLite journal")
    lb.add_argument(
        "--sort-by",
        choices=["sharpe_ratio", "total_return_pct", "created_at"],
        default="sharpe_ratio",
    )
    lb.add_argument("--limit", type=int, default=20)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "backtest":
        res = run_backtest(
            symbol=args.symbol,
            strategy=args.strategy,
            start_date=args.start,
            end_date=args.end,
            initial_capital=args.capital,
        )
        print(json.dumps(res.metrics.model_dump(), indent=2))

    elif args.command == "compare":
        results = compare_strategies(
            symbol=args.symbol,
            strategy_ids=args.strategies,
            start_date=args.start,
            end_date=args.end,
            initial_capital=args.capital,
        )
        summary = [
            {"strategy": r.strategy_name, **r.metrics.model_dump()} for r in results
        ]
        print(json.dumps(summary, indent=2))

    elif args.command == "portfolio":
        res = run_portfolio_backtest(
            symbols=args.symbols,
            start_date=args.start,
            end_date=args.end,
            mode=args.mode,
            top_n=args.top_n,
            rebalance_every_n_days=args.rebalance_days,
            lookback_days=args.lookback_days,
            initial_capital=args.capital,
        )
        out = {
            "mode": res.mode,
            "symbols": res.symbols,
            "metrics": res.metrics.model_dump(),
            "final_weights": res.final_weights,
            "correlation_matrix": res.correlation_matrix,
        }
        print(json.dumps(out, indent=2))

    elif args.command == "what-if-equity":
        res = simulate_what_if_equity(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            shares=args.shares,
            side=args.side,
            stop_loss_pct=args.stop_loss,
            take_profit_pct=args.take_profit,
        )
        out = res.model_dump(exclude={"timeline"})
        print(json.dumps(out, indent=2))

    elif args.command == "what-if-options":
        res = simulate_what_if_options(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            preset=args.preset,
            expiry_days=args.dte,
            contracts=args.contracts,
        )
        out = res.model_dump(exclude={"timeline", "payoff_curve"})
        print(json.dumps(out, indent=2))

    elif args.command == "options-heatmap":
        label, legs = build_option_structure(
            preset=args.preset,
            spot_price=args.spot,
            expiry_days=args.dte,
            contracts=args.contracts,
            implied_volatility=args.entry_iv,
            width_pct=args.width_pct,
        )
        hm = generate_options_heatmap(
            legs=legs,
            spot=args.spot,
            entry_iv=args.entry_iv,
            iv_shift_pct=args.iv_shift,
        )
        print(json.dumps({"strategy_label": label, **hm.model_dump()}, indent=2))

    elif args.command == "options-backtest":
        res = run_recurring_options_backtest(
            symbol=args.symbol,
            strategy_type=args.strategy_type,
            start_date=args.start,
            end_date=args.end,
            initial_capital=args.capital,
            dte=args.dte,
            contracts=args.contracts,
            profit_target_pct=args.profit_target,
            stop_loss_pct=args.stop_loss,
        )
        out = {
            "strategy_name": res.strategy_name,
            "metrics": res.metrics.model_dump(),
            "parameters": res.parameters,
            "notes": res.notes,
        }
        print(json.dumps(out, indent=2))

    elif args.command == "walk-forward":
        grid = (
            {"fast_window": [5, 10, 15, 20], "slow_window": [25, 40, 60]}
            if args.strategy == "sma_crossover"
            else {"oversold": [25, 30, 35], "overbought": [65, 70, 75]}
        )
        wf = run_walk_forward_sweep(
            symbol=args.symbol,
            strategy_id=args.strategy,
            param_grid=grid,
            start_date=args.start,
            end_date=args.end,
            train_ratio=args.train_ratio,
            initial_capital=args.capital,
            metric=args.metric,
        )
        out = wf.model_dump(exclude={"trials"})
        out["trial_count"] = len(wf.trials)
        print(json.dumps(out, indent=2))

    elif args.command == "custom-rule":
        spec = parse_natural_language_rule(args.rule, name=args.name)
        res = run_backtest(
            symbol=args.symbol,
            strategy=CustomRuleStrategy(spec),
            start_date=args.start,
            end_date=args.end,
            initial_capital=args.capital,
        )
        out = {
            "parsed_spec": spec.model_dump(),
            "metrics": res.metrics.model_dump(),
            "trade_count": len(res.trades),
        }
        print(json.dumps(out, indent=2))

    elif args.command == "ai-committee":
        prov = get_data_provider()
        bars = prov.get_historical_bars(args.symbol, args.start, args.end)
        df = compute_indicators(bars)
        decision = run_ai_committee(
            symbol=args.symbol,
            history=df,
            fundamentals=prov.get_fundamentals(args.symbol),
            news=prov.get_recent_news(args.symbol),
            provider=args.provider,
        )
        print(json.dumps(decision.model_dump(), indent=2))

    elif args.command == "leaderboard":
        lb = ExperimentJournal().get_leaderboard(sort_by=args.sort_by, limit=args.limit)
        print(json.dumps(lb, indent=2))


if __name__ == "__main__":
    main()
