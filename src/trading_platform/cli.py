"""Command-line interface for running backtests, what-if options, and AI committee checks."""

from __future__ import annotations

import argparse
import json

from trading_platform.data import get_data_provider
from trading_platform.engine import (
    compare_strategies,
    run_backtest,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.indicators import compute_indicators
from trading_platform.strategies.ai_committee import run_ai_committee


def main() -> None:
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
        default=["sma_crossover", "rsi_mean_reversion", "macd_momentum", "ai_committee", "buy_and_hold"],
    )
    cmp_p.add_argument("--start", default="2024-01-01")
    cmp_p.add_argument("--end", default="2025-01-01")
    cmp_p.add_argument("--capital", type=float, default=100_000.0)

    # What-If Equity
    we = sub.add_parser("what-if-equity", help="Simulate a hypothetical stock trade over an interval")
    we.add_argument("--symbol", default="NVDA")
    we.add_argument("--start", default="2024-06-01")
    we.add_argument("--end", default="2024-12-31")
    we.add_argument("--shares", type=float, default=100.0)
    we.add_argument("--side", default="LONG")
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

    # AI Committee
    ai = sub.add_parser("ai-committee", help="Run the Multi-Agent AI Research Committee")
    ai.add_argument("--symbol", default="NVDA")
    ai.add_argument("--start", default="2024-06-01")
    ai.add_argument("--end", default="2025-01-01")
    ai.add_argument("--provider", default=None)

    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
