"""Deterministic risk guardrails: sizing, stop-loss, and drawdown circuit breakers."""

from __future__ import annotations

from dataclasses import dataclass

from trading_platform.config import get_settings


@dataclass
class RiskConfig:
    max_position_pct: float = 0.25
    max_portfolio_drawdown_pct: float = 0.20
    default_stop_loss_pct: float = 0.08
    default_take_profit_pct: float = 0.20
    min_confidence: float = 0.35


class RiskManager:
    """Enforces hard mathematical risk limits independent of any LLM or strategy."""

    def __init__(self, config: RiskConfig | None = None):
        settings = get_settings()
        self.config = config or RiskConfig(
            max_position_pct=settings.max_position_pct,
            max_portfolio_drawdown_pct=settings.max_portfolio_drawdown_pct,
            default_stop_loss_pct=settings.default_stop_loss_pct,
        )

    def check_drawdown_breaker(self, current_equity: float, peak_equity: float) -> bool:
        """Return True if portfolio drawdown breached the circuit breaker."""
        if peak_equity <= 0:
            return False
        dd = (peak_equity - current_equity) / peak_equity
        return dd >= self.config.max_portfolio_drawdown_pct

    def compute_position_size(
        self,
        portfolio_equity: float,
        available_cash: float,
        price: float,
        requested_weight: float | None = None,
        confidence: float = 1.0,
    ) -> int:
        """Compute deterministic share quantity subject to allocation and cash caps."""
        if price <= 0 or portfolio_equity <= 0 or available_cash <= 0:
            return 0
        if confidence < self.config.min_confidence:
            return 0

        target_weight = (
            requested_weight
            if requested_weight is not None
            else self.config.max_position_pct
        )
        capped_weight = min(max(target_weight, 0.0), self.config.max_position_pct)
        scaled_weight = capped_weight * min(max(confidence, 0.0), 1.0)
        dollar_budget = min(portfolio_equity * scaled_weight, available_cash)
        return int(dollar_budget // price)

    def evaluate_exit_triggers(
        self,
        entry_price: float,
        current_price: float,
        side: str = "LONG",
        stop_loss_pct: float | None = None,
        take_profit_pct: float | None = None,
    ) -> str | None:
        """Return exit reason string if stop-loss or take-profit is hit, else None."""
        if entry_price <= 0:
            return None

        sl = stop_loss_pct if stop_loss_pct is not None else self.config.default_stop_loss_pct
        tp = take_profit_pct if take_profit_pct is not None else self.config.default_take_profit_pct

        side_upper = side.strip().upper()
        if side_upper == "LONG":
            ret = (current_price - entry_price) / entry_price
        elif side_upper == "SHORT":
            ret = (entry_price - current_price) / entry_price
        else:
            raise ValueError(f"Unsupported side '{side}'. Must be 'LONG' or 'SHORT'.")

        if sl and sl > 0 and ret <= -sl:
            return f"Stop-Loss Triggered ({ret * 100:.2f}%)"
        if tp and tp > 0 and ret >= tp:
            return f"Take-Profit Triggered (+{ret * 100:.2f}%)"
        return None
