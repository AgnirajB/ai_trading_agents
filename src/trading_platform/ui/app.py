"""Interactive Streamlit Dashboard for the AI Paper Trading & Strategy Simulation Platform."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_platform.config import get_settings
from trading_platform.data import get_data_provider
from trading_platform.engine import (
    compare_strategies,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.execution import AlpacaPaperBroker
from trading_platform.indicators import compute_indicators
from trading_platform.risk import RiskConfig
from trading_platform.strategies import list_strategies
from trading_platform.strategies.ai_committee import run_ai_committee

st.set_page_config(
    page_title="AI Paper Trading & Strategy Lab",
    page_icon="📈",
    layout="wide",
)

settings = get_settings()

st.title("📈 AI Paper Trading & Strategy Simulation Platform")
st.caption(
    "PAPER MONEY ONLY • Test equity strategies, options structures, What-If intervals, "
    "Multi-Agent AI Committees, and Alpaca Paper Trading + MCP."
)

tab_bt, tab_opt, tab_eq, tab_ai, tab_alpaca = st.tabs(
    [
        "📊 Strategy Backtest & Compare",
        "🎯 What-If Options Simulator",
        "🧪 What-If Equity Replay",
        "🤖 Multi-Agent AI Committee",
        "🏦 Alpaca Paper & MCP Hub",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Strategy Backtest & Multi-Strategy Comparison
# ---------------------------------------------------------------------------
with tab_bt:
    st.subheader("Compare Trading Strategies on Real Market Data")
    all_strats = list_strategies()
    strat_ids = [s["id"] for s in all_strats]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bt_symbol = st.text_input("Ticker Symbol", value="AAPL", key="bt_sym").upper()
    with col2:
        bt_start = st.date_input("Start Date", value=date(2024, 1, 1), key="bt_start")
    with col3:
        bt_end = st.date_input("End Date", value=date(2025, 1, 1), key="bt_end")
    with col4:
        bt_capital = st.number_input(
            "Initial Paper Capital ($)", min_value=1000.0, value=100000.0, step=5000.0
        )

    c_r1, c_r2, c_r3 = st.columns(3)
    with c_r1:
        selected_strats = st.multiselect(
            "Strategies to Compare",
            options=strat_ids,
            default=["sma_crossover", "rsi_mean_reversion", "macd_momentum", "ai_committee", "buy_and_hold"],
        )
    with c_r2:
        max_pos = st.slider("Max Position Allocation (%)", 5, 100, 25) / 100.0
    with c_r3:
        stop_loss = st.slider("Hard Stop-Loss (%)", 0, 30, 8) / 100.0

    if st.button("Run Strategy Simulation", type="primary", key="run_bt"):
        if not selected_strats:
            st.warning("Select at least one strategy.")
        else:
            with st.spinner(f"Fetching market data for {bt_symbol} and running strategies..."):
                try:
                    results = compare_strategies(
                        symbol=bt_symbol,
                        strategy_ids=selected_strats,
                        start_date=str(bt_start),
                        end_date=str(bt_end),
                        initial_capital=bt_capital,
                        risk_config=RiskConfig(
                            max_position_pct=max_pos, default_stop_loss_pct=stop_loss
                        ),
                    )
                    # Metrics table
                    rows = []
                    for r in results:
                        m = r.metrics
                        rows.append(
                            {
                                "Strategy": r.strategy_name,
                                "Final Equity ($)": m.final_equity,
                                "Total Return (%)": m.total_return_pct,
                                "CAGR (%)": m.cagr_pct,
                                "Sharpe": m.sharpe_ratio,
                                "Max Drawdown (%)": m.max_drawdown_pct,
                                "Win Rate (%)": m.win_rate_pct,
                                "Profit Factor": m.profit_factor,
                                "Trades": m.total_trades,
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                    # Equity Curve Comparison Chart
                    fig = go.Figure()
                    for r in results:
                        dates = [p.date for p in r.equity_curve]
                        eq = [p.equity for p in r.equity_curve]
                        fig.add_trace(go.Scatter(x=dates, y=eq, mode="lines", name=r.strategy_name))
                    fig.update_layout(
                        title=f"{bt_symbol} Strategy Equity Curves ({bt_start} to {bt_end})",
                        xaxis_title="Date",
                        yaxis_title="Paper Portfolio Equity ($)",
                        height=450,
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Trade ledger explorer
                    chosen = st.selectbox(
                        "Inspect Trade Ledger for Strategy",
                        options=[r.strategy_name for r in results],
                    )
                    chosen_res = next(r for r in results if r.strategy_name == chosen)
                    if chosen_res.trades:
                        st.dataframe(
                            pd.DataFrame([t.model_dump() for t in chosen_res.trades]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No completed trades for this strategy in the selected interval.")
                except Exception as exc:
                    st.error(f"Simulation failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 2: What-If Options Simulator
# ---------------------------------------------------------------------------
with tab_opt:
    st.subheader("What-If Options Strategy & Greeks Simulator")
    o1, o2, o3, o4 = st.columns(4)
    with o1:
        opt_symbol = st.text_input("Underlying Ticker", value="AAPL", key="opt_sym").upper()
    with o2:
        opt_preset = st.selectbox(
            "Options Strategy",
            options=[
                "long_call",
                "long_put",
                "bull_call_spread",
                "bear_put_spread",
                "long_straddle",
                "iron_condor",
                "short_put",
            ],
            index=2,
        )
    with o3:
        opt_start = st.date_input("Entry Date", value=date(2024, 9, 1), key="opt_start")
    with o4:
        opt_end = st.date_input("Max End Date", value=date(2024, 11, 1), key="opt_end")

    o5, o6, o7, o8 = st.columns(4)
    with o5:
        opt_dte = st.number_input("Days to Expiration (DTE)", min_value=5, max_value=365, value=30)
    with o6:
        opt_contracts = st.number_input("Contracts", min_value=1, max_value=50, value=1)
    with o7:
        opt_tp = st.slider("Profit Target (% of risk)", 0, 200, 50) / 100.0
    with o8:
        opt_sl = st.slider("Stop Loss (% of risk)", 0, 100, 40) / 100.0

    if st.button("Simulate Options Trade", type="primary", key="run_opt"):
        with st.spinner(f"Simulating {opt_preset} on {opt_symbol}..."):
            try:
                res = simulate_what_if_options(
                    symbol=opt_symbol,
                    start_date=str(opt_start),
                    end_date=str(opt_end),
                    preset=opt_preset,
                    expiry_days=int(opt_dte),
                    contracts=int(opt_contracts),
                    profit_target_pct=opt_tp if opt_tp > 0 else None,
                    stop_loss_pct=opt_sl if opt_sl > 0 else None,
                )
                st.success(f"**{res.strategy_label}** — Exit: {res.exit_reason}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Realized PnL ($)", f"${res.realized_pnl:,.2f}", f"{res.return_pct:+.1f}%")
                m2.metric("Entry Cost / Credit ($)", f"${res.initial_debit_or_credit:,.2f}")
                m3.metric("Max Profit Seen ($)", f"${res.max_profit_seen:,.2f}")
                m4.metric("Max Loss Seen ($)", f"${res.max_loss_seen:,.2f}")

                c_left, c_right = st.columns(2)
                with c_left:
                    tl_df = pd.DataFrame([p.model_dump() for p in res.timeline])
                    fig_pnl = go.Figure()
                    fig_pnl.add_trace(
                        go.Scatter(
                            x=tl_df["date"],
                            y=tl_df["unrealized_pnl"],
                            mode="lines+markers",
                            name="Position PnL ($)",
                        )
                    )
                    fig_pnl.update_layout(
                        title="Daily Mark-to-Market Option PnL ($)",
                        template="plotly_dark",
                        height=380,
                    )
                    st.plotly_chart(fig_pnl, use_container_width=True)

                with c_right:
                    payoff_df = pd.DataFrame(res.payoff_curve)
                    fig_pay = go.Figure()
                    fig_pay.add_trace(
                        go.Scatter(
                            x=payoff_df["underlying_price"],
                            y=payoff_df["expiration_pnl"],
                            mode="lines",
                            name="Expiration PnL",
                        )
                    )
                    fig_pay.add_hline(y=0, line_dash="dash", line_color="gray")
                    fig_pay.add_vline(
                        x=res.entry_underlying_price,
                        line_dash="dot",
                        annotation_text="Entry Spot",
                    )
                    fig_pay.update_layout(
                        title="Expiration Payoff Diagram",
                        xaxis_title=f"{opt_symbol} Price at Expiration ($)",
                        yaxis_title="PnL ($)",
                        template="plotly_dark",
                        height=380,
                    )
                    st.plotly_chart(fig_pay, use_container_width=True)

                with st.expander("View Daily Greeks & Mark-to-Market Ledger"):
                    st.dataframe(tl_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Options simulation failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 3: What-If Equity Replay
# ---------------------------------------------------------------------------
with tab_eq:
    st.subheader("What-If Equity Trade Replay")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        eq_symbol = st.text_input("Ticker", value="NVDA", key="eq_sym").upper()
    with e2:
        eq_side = st.selectbox("Side", options=["LONG", "SHORT"])
    with e3:
        eq_shares = st.number_input("Shares", min_value=1.0, value=100.0, step=10.0)
    with e4:
        eq_start = st.date_input("Entry Date", value=date(2024, 6, 1), key="eq_start")

    e5, e6, e7 = st.columns(3)
    with e5:
        eq_end = st.date_input("End Date", value=date(2024, 12, 31), key="eq_end")
    with e6:
        eq_sl = st.slider("Stop Loss (%)", 0, 50, 10, key="eq_sl") / 100.0
    with e7:
        eq_tp = st.slider("Take Profit (%)", 0, 200, 30, key="eq_tp") / 100.0

    if st.button("Replay Equity Trade", type="primary", key="run_eq"):
        with st.spinner(f"Replaying {eq_side} {eq_shares} {eq_symbol}..."):
            try:
                res = simulate_what_if_equity(
                    symbol=eq_symbol,
                    start_date=str(eq_start),
                    end_date=str(eq_end),
                    shares=eq_shares,
                    side=eq_side,
                    stop_loss_pct=eq_sl if eq_sl > 0 else None,
                    take_profit_pct=eq_tp if eq_tp > 0 else None,
                )
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Realized PnL ($)", f"${res.realized_pnl:,.2f}", f"{res.return_pct:+.2f}%")
                k2.metric("Entry / Exit Price", f"${res.entry_price} -> ${res.exit_price}")
                k3.metric("Max Gain Seen", f"{res.max_gain_pct:+.2f}%")
                k4.metric("Max Drawdown", f"-{res.max_drawdown_pct:.2f}%")
                st.info(f"Exit Reason: **{res.exit_reason}** on {res.exit_date}")

                tl = pd.DataFrame(res.timeline)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=tl["date"], y=tl["unrealized_pnl"], mode="lines", name="PnL ($)"))
                fig.update_layout(title=f"{eq_symbol} Trade PnL Over Time", template="plotly_dark", height=380)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.error(f"Equity replay failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 4: Multi-Agent AI Research Committee
# ---------------------------------------------------------------------------
with tab_ai:
    st.subheader("Multi-Agent AI Research & Risk Committee")
    st.caption(
        "Inspired by TradingAgents + ai-hedge-fund + TradeRank: "
        "Python pre-computes all indicators -> Analysts evaluate -> Bull vs. Bear Debate -> Deterministic Risk Manager."
    )
    a1, a2, a3 = st.columns(3)
    with a1:
        ai_sym = st.text_input("Ticker", value="NVDA", key="ai_sym").upper()
    with a2:
        ai_provider = st.selectbox(
            "LLM Provider", options=["mock", "gemini", "openai", "anthropic", "ollama"]
        )
    with a3:
        ai_end = st.date_input("As-Of Date", value=date(2025, 1, 1), key="ai_end")

    if st.button("Convene AI Committee", type="primary", key="run_ai"):
        with st.spinner(f"Running multi-agent committee for {ai_sym}..."):
            try:
                prov = get_data_provider()
                start_d = str(ai_end - timedelta(days=180))
                bars = prov.get_historical_bars(ai_sym, start_d, str(ai_end))
                df = compute_indicators(bars)
                decision = run_ai_committee(
                    symbol=ai_sym,
                    history=df,
                    fundamentals=prov.get_fundamentals(ai_sym),
                    news=prov.get_recent_news(ai_sym),
                    provider=ai_provider,
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Action", decision.final_action.value)
                c2.metric("Confidence", f"{decision.confidence * 100:.0f}%")
                c3.metric("Recommended Size", f"{decision.recommended_position_pct * 100:.1f}%")
                c4.metric("Hard Stop / Target", f"${decision.stop_loss_price} / ${decision.take_profit_price}")

                st.warning(f"**Risk Manager Verdict:** {decision.risk_manager_verdict}")

                b1, b2 = st.columns(2)
                with b1:
                    st.success(f"### 🐂 Bull Researcher\n{decision.bull_case}")
                with b2:
                    st.error(f"### 🐻 Bear Researcher\n{decision.bear_case}")

                st.markdown("### Specialist Analyst Reports")
                for rep in decision.analysts:
                    st.markdown(
                        f"- **{rep.role}** (`{rep.stance.value}`, conf `{rep.confidence:.2f}`): {rep.summary}"
                    )
            except Exception as exc:
                st.error(f"AI Committee error: {exc}")

# ---------------------------------------------------------------------------
# TAB 5: Live Alpaca Paper Trading & MCP Hub
# ---------------------------------------------------------------------------
with tab_alpaca:
    st.subheader("Live Paper Trading (Alpaca) & MCP Server Integration")
    st.info(
        "Safety Lock Active: `PAPER_ONLY = True`. Live real-money trading is permanently disabled."
    )

    if settings.has_alpaca_credentials:
        if st.button("Refresh Alpaca Paper Account"):
            try:
                broker = AlpacaPaperBroker()
                acct = broker.get_account_summary()
                p1, p2, p3 = st.columns(3)
                p1.metric("Paper Equity ($)", f"${acct['equity']:,.2f}")
                p2.metric("Paper Cash ($)", f"${acct['cash']:,.2f}")
                p3.metric("Buying Power ($)", f"${acct['buying_power']:,.2f}")

                positions = broker.get_positions()
                if positions:
                    st.dataframe(pd.DataFrame(positions), use_container_width=True, hide_index=True)
                else:
                    st.info("No open paper positions in your Alpaca Paper account.")
            except Exception as exc:
                st.error(f"Alpaca Paper API error: {exc}")
    else:
        st.warning(
            "No Alpaca Paper API keys detected in `.env`. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` "
            "(from https://app.alpaca.markets/paper/dashboard/overview) to connect live paper trading."
        )

    st.markdown("### Ready-to-Use Alpaca MCP Server Configuration")
    mcp_path = Path("mcp/mcp_config.example.json")
    mcp_text = (
        mcp_path.read_text()
        if mcp_path.exists()
        else json.dumps({"mcpServers": {"alpaca-paper": {"command": "uvx", "args": ["alpaca-mcp-server"]}}}, indent=2)
    )
    st.code(mcp_text, language="json")
