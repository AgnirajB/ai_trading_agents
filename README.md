# AI Paper Trading & Strategy Simulation Platform

A modular, **paper-money-only** trading strategy research, options simulation, and AI agent platform combining ideas from **TradingAgents**, **ai-hedge-fund**, **NautilusTrader**, **TradeRank**, and **Alpaca Paper Trading + MCP**.

> **Safety Guarantee:** `PAPER_ONLY = True` is enforced at both configuration and broker-adapter layers. Live real-money trading is permanently disabled.

## Features

1. **Historical Strategy Backtester & Multi-Strategy Comparator**
   - Test and compare multiple strategies side-by-side over any historical date range on real market data (`yfinance` zero-key default or `alpaca-py`).
   - Built-in strategies: `sma_crossover`, `rsi_mean_reversion`, `macd_momentum`, `bollinger_breakout`, `ai_committee`, and `buy_and_hold`.
   - Full tearsheet: Total Return, CAGR, Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, Equity Curve, and Trade Ledger.
2. **"What-If" Options & Equity Interval Simulator**
   - Replay hypothetical stock trades (`LONG` / `SHORT` with stop-loss & take-profit) over any historical window.
   - Simulate single-leg & multi-leg options (`long_call`, `long_put`, `short_put`, `bull_call_spread`, `bear_put_spread`, `long_straddle`, `iron_condor`) with Black-Scholes pricing, daily Greeks evolution (Delta, Gamma, Theta, Vega), and expiration payoff diagrams.
3. **Multi-Agent AI Research & Risk Committee**
   - Pre-computes all technical indicators & volatility in Python before prompting.
   - Runs **Technical**, **Fundamentals**, and **News/Sentiment** analysts → **Bull vs. Bear Pressure Test Debate** → **Deterministic Risk Manager** (hard allocation caps & stop-loss).
   - Supports **Gemini**, **OpenAI**, **Anthropic**, **Ollama**, and a zero-key deterministic **`mock`** mode.
4. **Alpaca Paper Trading & MCP Integration**
   - Hard-locked `paper=True` Alpaca broker adapter (`alpaca-py`) for live paper portfolio monitoring, option contract discovery, and paper order submission.
   - Ready-to-use `mcp/mcp_config.example.json` for connecting [`alpacahq/alpaca-mcp-server`](https://github.com/alpacahq/alpaca-mcp-server) to Claude Desktop, Cursor, or Antigravity.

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

## Running Tests

```bash
pytest -v
```
