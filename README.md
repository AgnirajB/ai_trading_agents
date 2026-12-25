# AI Paper Trading & Strategy Simulation Platform

A modular, **paper-money-only** trading strategy research, options simulation, and AI agent platform combining ideas from **TradingAgents**, **ai-hedge-fund**, **NautilusTrader**, **TradeRank**, and **Alpaca Paper Trading + MCP**.

> **Safety Guarantee:** `PAPER_ONLY = True` is enforced at both configuration and broker-adapter layers. Live real-money trading is permanently disabled.

## Features

1. **Historical Strategy Backtester & Multi-Strategy Comparator**
   - Test and compare multiple strategies side-by-side over any historical date range on real market data (`yfinance` zero-key default or `alpaca-py`).
   - Built-in strategies: `sma_crossover`, `rsi_mean_reversion`, `macd_momentum`, `bollinger_breakout`, `ai_committee`, and `buy_and_hold`.
   - Full tearsheet: Total Return, CAGR, Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, Equity Curve, and Trade Ledger.
2. **Portfolio-Level Multi-Ticker Backtesting & Rotation**
   - Backtest asset baskets (e.g., `SPY, QQQ, TLT, GLD, NVDA`) with `momentum_rotation`, `equal_weight`, or `inverse_volatility` rebalancing and interactive correlation heatmaps.
3. **Options Lab: 2D Scenario Heatmap (IV Crush), What-If & Recurring Wheel / Iron Condor Backtester**
   - **2D Options Heatmap:** OptionStrat-style `Price × Time` PnL matrix with an **IV Crush / Expansion** slider.
   - **Recurring Options Backtester:** Roll multi-cycle `wheel` (CSP → assignment → Covered Call), `covered_call`, `iron_condor`, `cash_secured_put`, and `bull_call_spread` strategies across full historical intervals.
   - **What-If Simulator:** Replay single equity or options trades with daily Greeks evolution and expiration payoff diagrams.
4. **Walk-Forward Optimization & Parameter Sweep**
   - Sweeps strategy parameter grids on an In-Sample train split and validates winners on an unseen Out-of-Sample test split with automatic overfitting detection.
5. **No-Code / Natural-Language Custom Strategy Builder**
   - Safely compile plain-English rules (zero `eval()`/`exec()`) like `"Buy when RSI < 35 and price > 50 SMA, exit when RSI > 70, take profit 15%, stop loss 6%"` and backtest immediately.
6. **Persistent Experiment Journal & Leaderboard (SQLite)**
   - Automatically logs runs to `data_cache/trading_journal.db` with a sortable strategy leaderboard.
7. **Multi-Agent AI Research & Risk Committee**
   - Pre-computes all technical indicators & volatility in Python before prompting, runs Technical/Fundamentals/Sentiment analysts → Bull vs. Bear Debate → Deterministic Risk Manager (`gemini`, `openai`, `anthropic`, `ollama`, or zero-key `mock`).
8. **Alpaca Paper Trading & MCP Integration**
   - Hard-locked `paper=True` Alpaca broker adapter (`alpaca-py`) with order quantity caps, optional `ALLOWED_SYMBOLS`, optional `X-API-Key` auth, and ready-to-use `mcp/mcp_config.example.json` for [`alpacahq/alpaca-mcp-server`](https://github.com/alpacahq/alpaca-mcp-server).

## Quickstart

```bash
# 1. Create virtual environment and install package in editable mode
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. (Optional) Configure Alpaca Paper keys or LLM keys
cp .env.example .env

# 3. Launch the Interactive Dashboard (Streamlit + Plotly)
streamlit run src/trading_platform/ui/app.py

# 4. Or run the FastAPI REST server
uvicorn trading_platform.api.main:app --reload
```

## CLI Examples

```bash
# Compare 5 strategies on AAPL over 2024
trading-cli compare --symbol AAPL --start 2024-01-01 --end 2025-01-01

# What-If Options: simulate a 30-DTE Bull Call Spread on AAPL
trading-cli what-if-options --symbol AAPL --preset bull_call_spread --start 2024-09-01 --end 2024-11-01 --dte 30

# What-If Equity: simulate buying 100 shares of NVDA with 8% SL / 25% TP
trading-cli what-if-equity --symbol NVDA --shares 100 --start 2024-06-01 --end 2024-12-31

# Convene the Multi-Agent AI Committee
trading-cli ai-committee --symbol NVDA --start 2024-06-01 --end 2025-01-01
```

## Alpaca MCP Server Setup

Copy `mcp/mcp_config.example.json` into your MCP client config (Claude Desktop / Cursor / Antigravity) with your free Alpaca Paper Trading API keys from [Alpaca Paper Dashboard](https://app.alpaca.markets/paper/dashboard/overview):

```json
{
  "mcpServers": {
    "alpaca-paper": {
      "command": "uvx",
      "args": ["alpaca-mcp-server"],
      "env": {
        "ALPACA_API_KEY": "YOUR_ALPACA_PAPER_API_KEY",
        "ALPACA_SECRET_KEY": "YOUR_ALPACA_PAPER_SECRET_KEY",
        "ALPACA_PAPER_TRADE": "True"
      }
    }
  }
}
```

## Use as an AI Agent Skill (Claude, OpenAI Codex, Cursor, Antigravity)

This repository includes a portable, Agent Skills–compliant [`SKILL.md`](./SKILL.md) (also mirrored at [`.agents/skills/ai-trading-platform/SKILL.md`](./.agents/skills/ai-trading-platform/SKILL.md)) so AI coding and research agents can operate the platform directly with built-in paper-only guardrails:

- **OpenAI Codex CLI / Antigravity / Cursor:** Auto-discovered from `.agents/skills/ai-trading-platform/SKILL.md` when working in this repo (or install globally with `npx skills add AgnirajB/ai_trading_agents`).
- **Claude Code:** Copy `SKILL.md` into `.claude/skills/ai-trading-platform/SKILL.md` or `~/.claude/skills/ai-trading-platform/SKILL.md` (or run `npx skills add AgnirajB/ai_trading_agents`).
- **Claude.ai / ChatGPT Custom GPTs / Projects:** Upload `SKILL.md` as skill/project instructions alongside your local MCP or REST API server.

## Running Tests

```bash
pytest -v
```
