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
    run_backtest,
    run_portfolio_backtest,
    run_recurring_options_backtest,
    run_walk_forward_sweep,
    simulate_what_if_equity,
    simulate_what_if_options,
)
from trading_platform.execution import AlpacaPaperBroker
from trading_platform.indicators import compute_indicators
from trading_platform.options import build_option_structure, generate_options_heatmap
from trading_platform.risk import RiskConfig
from trading_platform.storage import ExperimentJournal
from trading_platform.strategies import list_strategies
from trading_platform.strategies.ai_committee import run_ai_committee
from trading_platform.strategies.custom_rules import (
    CustomRuleStrategy,
    parse_natural_language_rule,
)

st.set_page_config(
    page_title="AI Paper Trading & Strategy Lab",
    page_icon="📈",
    layout="wide",
)

settings = get_settings()
journal = ExperimentJournal()

st.title("📈 AI Paper Trading & Strategy Simulation Platform")
st.caption(
    "PAPER MONEY ONLY • Strategy Backtester • Portfolio Rotation • 2D Options Heatmap & Wheel • "
    "Walk-Forward Optimizer • Custom NL Rules • AI Committee • Alpaca Paper + MCP"
)

(
    tab_bt,
    tab_port,
    tab_opt,
    tab_eq,
    tab_wf,
    tab_custom,
    tab_ai,
    tab_journal,
    tab_alpaca,
) = st.tabs(
    [
        "📊 Strategy Compare",
        "🌐 Portfolio Rotation",
        "🎯 Options Lab & Heatmap",
        "🧪 What-If Equity",
        "🔬 Walk-Forward",
        "🧩 Custom Rule Builder",
        "🤖 AI Committee",
        "🏆 Journal & Leaderboard",
        "🏦 Alpaca Paper & MCP",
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
                    rows = []
                    for r in results:
                        m = r.metrics
                        journal.log_experiment(
                            run_type="strategy_backtest",
                            symbol=bt_symbol,
                            strategy_name=r.strategy_name,
                            start_date=r.start_date,
                            end_date=r.end_date,
                            total_return_pct=m.total_return_pct,
                            sharpe_ratio=m.sharpe_ratio,
                            max_drawdown_pct=m.max_drawdown_pct,
                            total_trades=m.total_trades,
                        )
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

                    fig = go.Figure()
                    for r in results:
                        fig.add_trace(
                            go.Scatter(
                                x=[p.date for p in r.equity_curve],
                                y=[p.equity for p in r.equity_curve],
                                mode="lines",
                                name=r.strategy_name,
                            )
                        )
                    fig.update_layout(
                        title=f"{bt_symbol} Strategy Equity Curves ({bt_start} to {bt_end})",
                        xaxis_title="Date",
                        yaxis_title="Paper Portfolio Equity ($)",
                        height=440,
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig, use_container_width=True)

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
                except Exception as exc:
                    st.error(f"Simulation failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 2: Portfolio-Level Multi-Ticker Backtesting & Rotation (P1)
# ---------------------------------------------------------------------------
with tab_port:
    st.subheader("Portfolio-Level Multi-Ticker Backtesting & Momentum Rotation")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        port_tickers = st.text_input(
            "Basket Tickers (comma-separated)", value="SPY,QQQ,TLT,GLD,NVDA"
        )
    with p2:
        port_mode = st.selectbox(
            "Allocation Mode",
            options=["momentum_rotation", "equal_weight", "inverse_volatility"],
        )
    with p3:
        port_start = st.date_input("Start Date", value=date(2024, 1, 1), key="p_start")
    with p4:
        port_end = st.date_input("End Date", value=date(2025, 1, 1), key="p_end")

    p5, p6, p7 = st.columns(3)
    with p5:
        port_top_n = st.number_input("Top-N Momentum Holdings", min_value=1, max_value=10, value=2)
    with p6:
        port_rebal = st.number_input("Rebalance Every N Trading Days", min_value=5, max_value=126, value=21)
    with p7:
        port_lb = st.number_input("Momentum/Vol Lookback Days", min_value=10, max_value=252, value=63)

    if st.button("Run Portfolio Rotation Backtest", type="primary", key="run_port"):
        symbols = [s.strip().upper() for s in port_tickers.split(",") if s.strip()]
        with st.spinner(f"Backtesting {port_mode} across {symbols}..."):
            try:
                pres = run_portfolio_backtest(
                    symbols=symbols,
                    start_date=str(port_start),
                    end_date=str(port_end),
                    mode=port_mode,
                    top_n=int(port_top_n),
                    rebalance_every_n_days=int(port_rebal),
                    lookback_days=int(port_lb),
                )
                journal.log_experiment(
                    run_type="portfolio",
                    symbol=",".join(pres.symbols),
                    strategy_name=pres.mode,
                    start_date=pres.start_date,
                    end_date=pres.end_date,
                    total_return_pct=pres.metrics.total_return_pct,
                    sharpe_ratio=pres.metrics.sharpe_ratio,
                    max_drawdown_pct=pres.metrics.max_drawdown_pct,
                    total_trades=pres.metrics.total_trades,
                )
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Return", f"{pres.metrics.total_return_pct:+.2f}%")
                k2.metric("Equal-Weight Benchmark", f"{pres.metrics.benchmark_return_pct:+.2f}%")
                k3.metric("Sharpe Ratio", f"{pres.metrics.sharpe_ratio:.2f}")
                k4.metric("Max Drawdown", f"-{pres.metrics.max_drawdown_pct:.2f}%")

                c_eq, c_corr = st.columns([3, 2])
                with c_eq:
                    fig_p = go.Figure()
                    fig_p.add_trace(
                        go.Scatter(
                            x=[e.date for e in pres.equity_curve],
                            y=[e.equity for e in pres.equity_curve],
                            mode="lines",
                            name=f"Portfolio ({port_mode})",
                        )
                    )
                    fig_p.add_trace(
                        go.Scatter(
                            x=[e.date for e in pres.equity_curve],
                            y=[e.benchmark_equity for e in pres.equity_curve],
                            mode="lines",
                            line=dict(dash="dash"),
                            name="Equal-Weight Basket",
                        )
                    )
                    fig_p.update_layout(
                        title="Portfolio Equity vs Equal-Weight Benchmark",
                        template="plotly_dark",
                        height=400,
                    )
                    st.plotly_chart(fig_p, use_container_width=True)

                with c_corr:
                    corr_df = pd.DataFrame(pres.correlation_matrix)
                    fig_c = go.Figure(
                        data=go.Heatmap(
                            z=corr_df.values,
                            x=corr_df.columns,
                            y=corr_df.index,
                            zmin=-1,
                            zmax=1,
                            colorscale="RdBu",
                            text=corr_df.values,
                            texttemplate="%{text:.2f}",
                        )
                    )
                    fig_c.update_layout(
                        title="Asset Correlation Matrix",
                        template="plotly_dark",
                        height=400,
                    )
                    st.plotly_chart(fig_c, use_container_width=True)
            except Exception as exc:
                st.error(f"Portfolio simulation failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 3: Options Lab (What-If + 2D IV-Crush Heatmap + Recurring Wheel/IC) (P1)
# ---------------------------------------------------------------------------
with tab_opt:
    opt_mode = st.radio(
        "Options Lab Mode",
        options=[
            "2D Scenario Heatmap (Price x Time + IV Crush)",
            "What-If Single Options Trade",
            "Recurring Options Backtester (Wheel / Iron Condor / Covered Call)",
        ],
        horizontal=True,
    )

    if opt_mode == "2D Scenario Heatmap (Price x Time + IV Crush)":
        st.subheader("OptionStrat-Style 2D Options PnL Heatmap & IV Crush Simulator")
        h1, h2, h3, h4 = st.columns(4)
        with h1:
            hm_preset = st.selectbox(
                "Strategy",
                options=["iron_condor", "bull_call_spread", "bear_put_spread", "long_call", "long_put", "long_straddle", "short_put"],
            )
        with h2:
            hm_spot = st.number_input("Current Underlying Price ($)", min_value=5.0, value=220.0, step=5.0)
        with h3:
            hm_dte = st.number_input("DTE", min_value=5, max_value=180, value=30, key="hm_dte")
        with h4:
            hm_iv = st.slider("Entry IV (%)", 10, 120, 40) / 100.0

        h5, h6 = st.columns(2)
        with h5:
            hm_iv_shift = st.slider(
                "IV Crush / Expansion Shift (% relative, e.g. -30% = Earnings IV Crush)",
                -70,
                100,
                -25,
            ) / 100.0
        with h6:
            hm_width = st.slider("Spread Wing Width (%)", 2, 15, 5) / 100.0

        if st.button("Generate 2D Scenario Heatmap", type="primary"):
            label, legs = build_option_structure(
                preset=hm_preset,
                spot_price=hm_spot,
                expiry_days=int(hm_dte),
                implied_volatility=hm_iv,
                width_pct=hm_width,
            )
            hm = generate_options_heatmap(
                legs=legs,
                spot=hm_spot,
                entry_iv=hm_iv,
                iv_shift_pct=hm_iv_shift,
            )
            st.success(
                f"**{label}** | Entry IV: `{hm.entry_iv * 100:.1f}%` -> Scenario IV: `{hm.scenario_iv * 100:.1f}%` | "
                f"Initial Value: `${hm.initial_value:,.2f}` | Capital at Risk: `${hm.capital_at_risk:,.2f}`"
            )
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=hm.pnl_matrix,
                    x=[f"Day {d}" for d in hm.days_elapsed],
                    y=[f"${p:.1f}" for p in hm.prices],
                    colorscale="RdYlGn",
                    zmid=0,
                    text=hm.pnl_matrix,
                    texttemplate="$%{text:.0f}",
                )
            )
            fig_hm.update_layout(
                title=f"2D Theoretical PnL ($) Heatmap — {label}",
                xaxis_title="Days Elapsed",
                yaxis_title="Underlying Price ($)",
                template="plotly_dark",
                height=520,
            )
            st.plotly_chart(fig_hm, use_container_width=True)

    elif opt_mode == "Recurring Options Backtester (Wheel / Iron Condor / Covered Call)":
        st.subheader("Recurring Rolling Options Strategy Backtester")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            ro_sym = st.text_input("Ticker", value="SPY", key="ro_sym").upper()
        with r2:
            ro_type = st.selectbox(
                "Recurring Strategy",
                options=["wheel", "iron_condor", "covered_call", "cash_secured_put", "bull_call_spread"],
            )
        with r3:
            ro_start = st.date_input("Start Date", value=date(2024, 1, 1), key="ro_start")
        with r4:
            ro_end = st.date_input("End Date", value=date(2025, 1, 1), key="ro_end")

        r5, r6, r7 = st.columns(3)
        with r5:
            ro_dte = st.number_input("Cycle DTE", min_value=7, max_value=90, value=30)
        with r6:
            ro_tp = st.slider("Take Profit (% of max credit/risk)", 10, 100, 50) / 100.0
        with r7:
            ro_sl = st.slider("Stop Loss (% of max credit/risk)", 25, 250, 100) / 100.0

        if st.button("Run Recurring Options Backtest", type="primary"):
            with st.spinner(f"Rolling {ro_type} on {ro_sym}..."):
                try:
                    res = run_recurring_options_backtest(
                        symbol=ro_sym,
                        strategy_type=ro_type,
                        start_date=str(ro_start),
                        end_date=str(ro_end),
                        dte=int(ro_dte),
                        profit_target_pct=ro_tp,
                        stop_loss_pct=ro_sl,
                    )
                    journal.log_experiment(
                        run_type="recurring_options",
                        symbol=ro_sym,
                        strategy_name=res.strategy_name,
                        start_date=res.start_date,
                        end_date=res.end_date,
                        total_return_pct=res.metrics.total_return_pct,
                        sharpe_ratio=res.metrics.sharpe_ratio,
                        max_drawdown_pct=res.metrics.max_drawdown_pct,
                        total_trades=res.metrics.total_trades,
                    )
                    m = res.metrics
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Return", f"{m.total_return_pct:+.2f}%", f"Final ${m.final_equity:,.0f}")
                    c2.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
                    c3.metric("Win Rate", f"{m.win_rate_pct:.1f}% ({m.total_trades} cycles)")
                    c4.metric("Max Drawdown", f"-{m.max_drawdown_pct:.2f}%")

                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=[p.date for p in res.equity_curve],
                            y=[p.equity for p in res.equity_curve],
                            mode="lines",
                            name=res.strategy_name,
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[p.date for p in res.equity_curve],
                            y=[p.benchmark_equity for p in res.equity_curve],
                            mode="lines",
                            line=dict(dash="dash"),
                            name=f"{ro_sym} Buy & Hold",
                        )
                    )
                    fig.update_layout(title=f"Recurring {ro_type} Equity Curve", template="plotly_dark", height=420)
                    st.plotly_chart(fig, use_container_width=True)
                    if res.trades:
                        st.dataframe(pd.DataFrame([t.model_dump() for t in res.trades]), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Recurring options backtest failed: {exc}")

    else:
        st.subheader("What-If Single Options Trade Replay")
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            opt_symbol = st.text_input("Underlying Ticker", value="AAPL", key="opt_sym").upper()
        with o2:
            opt_preset = st.selectbox(
                "Options Strategy",
                options=["long_call", "long_put", "bull_call_spread", "bear_put_spread", "long_straddle", "iron_condor", "short_put"],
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
                        fig_pnl.add_trace(go.Scatter(x=tl_df["date"], y=tl_df["unrealized_pnl"], mode="lines+markers"))
                        fig_pnl.update_layout(title="Daily Mark-to-Market PnL ($)", template="plotly_dark", height=360)
                        st.plotly_chart(fig_pnl, use_container_width=True)
                    with c_right:
                        payoff_df = pd.DataFrame(res.payoff_curve)
                        fig_pay = go.Figure()
                        fig_pay.add_trace(go.Scatter(x=payoff_df["underlying_price"], y=payoff_df["expiration_pnl"], mode="lines"))
                        fig_pay.add_hline(y=0, line_dash="dash", line_color="gray")
                        fig_pay.update_layout(title="Expiration Payoff Diagram", template="plotly_dark", height=360)
                        st.plotly_chart(fig_pay, use_container_width=True)
                except Exception as exc:
                    st.error(f"Options simulation failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 4: What-If Equity Replay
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
# TAB 5: Walk-Forward Optimization & Parameter Sweep (P2)
# ---------------------------------------------------------------------------
with tab_wf:
    st.subheader("Walk-Forward Parameter Sweep (In-Sample vs Out-of-Sample)")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        wf_sym = st.text_input("Ticker", value="AAPL", key="wf_sym").upper()
    with w2:
        wf_strat = st.selectbox("Strategy to Optimize", options=["sma_crossover", "rsi_mean_reversion"])
    with w3:
        wf_start = st.date_input("Start Date", value=date(2023, 1, 1), key="wf_start")
    with w4:
        wf_end = st.date_input("End Date", value=date(2025, 1, 1), key="wf_end")

    wf_train_ratio = st.slider("In-Sample Train Split (%)", 50, 85, 70) / 100.0
    if st.button("Run Walk-Forward Sweep", type="primary"):
        grid = (
            {"fast_window": [5, 10, 15, 20], "slow_window": [25, 40, 60]}
            if wf_strat == "sma_crossover"
            else {"oversold": [25, 30, 35], "overbought": [65, 70, 75]}
        )
        with st.spinner("Running walk-forward parameter sweep..."):
            try:
                wf = run_walk_forward_sweep(
                    symbol=wf_sym,
                    strategy_id=wf_strat,
                    param_grid=grid,
                    start_date=str(wf_start),
                    end_date=str(wf_end),
                    train_ratio=wf_train_ratio,
                )
                st.success(f"Best In-Sample Parameters: `{wf.best_params}`")
                if wf.overfitting_warning:
                    st.warning(wf.overfitting_warning)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"#### In-Sample ({wf.train_start} to {wf.train_end})")
                    st.json(wf.best_in_sample.model_dump())
                with c2:
                    st.markdown(f"#### Out-of-Sample ({wf.test_start} to {wf.test_end})")
                    st.json(wf.best_out_of_sample.model_dump())
                trial_rows = [
                    {
                        "Params": json.dumps(t.params),
                        "Train Return (%)": t.in_sample_metrics.total_return_pct,
                        "Train Sharpe": t.in_sample_metrics.sharpe_ratio,
                        "Test Return (%)": t.out_of_sample_metrics.total_return_pct,
                        "Test Sharpe": t.out_of_sample_metrics.sharpe_ratio,
                    }
                    for t in wf.trials
                ]
                st.dataframe(pd.DataFrame(trial_rows), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Walk-forward sweep failed: {exc}")

# ---------------------------------------------------------------------------
# TAB 6: Custom Strategy Builder (No-Code / Natural Language Rules) (P2)
# ---------------------------------------------------------------------------
with tab_custom:
    st.subheader("No-Code & Natural-Language Strategy Builder")
    st.caption(
        "Supported indicators: `price`/`close`, `rsi`, `sma_20`, `sma_50`, `sma_200`, `ema_12`, `ema_26`, "
        "`macd`, `macd_hist`, `bb_upper`, `bb_lower`, `bb_mid`, `atr`."
    )
    nl_rule = st.text_area(
        "Describe Your Trading Rule",
        value="Buy when RSI < 35 and price > 50 SMA, exit when RSI > 70, take profit 15%, stop loss 6%",
        height=90,
    )
    cr1, cr2, cr3 = st.columns(3)
    with cr1:
        cr_sym = st.text_input("Ticker", value="MSFT", key="cr_sym").upper()
    with cr2:
        cr_start = st.date_input("Start Date", value=date(2024, 1, 1), key="cr_start")
    with cr3:
        cr_end = st.date_input("End Date", value=date(2025, 1, 1), key="cr_end")

    if st.button("Compile & Backtest Custom Rule", type="primary"):
        try:
            spec = parse_natural_language_rule(nl_rule, name="custom_nl_strategy")
            st.json(spec.model_dump())
            res = run_backtest(
                symbol=cr_sym,
                strategy=CustomRuleStrategy(spec),
                start_date=str(cr_start),
                end_date=str(cr_end),
            )
            journal.log_experiment(
                run_type="custom_rule",
                symbol=cr_sym,
                strategy_name=spec.name,
                start_date=res.start_date,
                end_date=res.end_date,
                total_return_pct=res.metrics.total_return_pct,
                sharpe_ratio=res.metrics.sharpe_ratio,
                max_drawdown_pct=res.metrics.max_drawdown_pct,
                total_trades=res.metrics.total_trades,
                payload={"rule_text": nl_rule},
            )
            m = res.metrics
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Return", f"{m.total_return_pct:+.2f}%")
            k2.metric("Benchmark Return", f"{m.benchmark_return_pct:+.2f}%")
            k3.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
            k4.metric("Trades / Win Rate", f"{m.total_trades} / {m.win_rate_pct:.0f}%")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[p.date for p in res.equity_curve], y=[p.equity for p in res.equity_curve], name="Custom Rule"))
            fig.add_trace(go.Scatter(x=[p.date for p in res.equity_curve], y=[p.benchmark_equity for p in res.equity_curve], name="Buy & Hold", line=dict(dash="dash")))
            fig.update_layout(title=f"Custom Rule Performance on {cr_sym}", template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.error(f"Rule error: {exc}")

# ---------------------------------------------------------------------------
# TAB 7: Multi-Agent AI Research Committee
# ---------------------------------------------------------------------------
with tab_ai:
    st.subheader("Multi-Agent AI Research & Risk Committee")
    a1, a2, a3 = st.columns(3)
    with a1:
        ai_sym = st.text_input("Ticker", value="NVDA", key="ai_sym").upper()
    with a2:
        ai_provider = st.selectbox("LLM Provider", options=["mock", "gemini", "openai", "anthropic", "ollama"])
    with a3:
        ai_end = st.date_input("As-Of Date", value=date(2025, 1, 1), key="ai_end")

    if st.button("Convene AI Committee", type="primary", key="run_ai"):
        try:
            prov = get_data_provider()
            bars = prov.get_historical_bars(ai_sym, str(ai_end - timedelta(days=180)), str(ai_end))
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
            for rep in decision.analysts:
                st.markdown(f"- **{rep.role}** (`{rep.stance.value}`, conf `{rep.confidence:.2f}`): {rep.summary}")
        except Exception as exc:
            st.error(f"AI Committee error: {exc}")

# ---------------------------------------------------------------------------
# TAB 8: Persistent Experiment Journal & Leaderboard (P2)
# ---------------------------------------------------------------------------
with tab_journal:
    st.subheader("Persistent Experiment Journal & Strategy Leaderboard (SQLite)")
    sort_col = st.selectbox("Rank By", options=["sharpe_ratio", "total_return_pct", "created_at"])
    lb = journal.get_leaderboard(sort_by=sort_col, limit=50)
    if lb:
        st.dataframe(pd.DataFrame(lb), use_container_width=True, hide_index=True)
    else:
        st.info("No experiments logged yet. Run any backtest, portfolio, options, or custom-rule simulation to populate the leaderboard!")

# ---------------------------------------------------------------------------
# TAB 9: Live Alpaca Paper Trading & MCP Hub
# ---------------------------------------------------------------------------
with tab_alpaca:
    st.subheader("Live Paper Trading (Alpaca) & MCP Server Integration")
    st.info("Safety Lock Active: `PAPER_ONLY = True`. Live real-money trading is permanently disabled.")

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
    mcp_text = mcp_path.read_text() if mcp_path.exists() else "{}"
    st.code(mcp_text, language="json")
