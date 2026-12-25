"""Alpaca Paper Trading broker adapter with hard-enforced `paper=True` safety lock."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from trading_platform.config import get_settings

_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,21}$")


class AlpacaPaperBroker:
    """Executes paper trades and reads account/positions/options from Alpaca Paper Trading.

    SAFETY: `paper=True` is hardcoded and cannot be overridden.
    """

    def __init__(self, api_key: str | None = None, secret_key: str | None = None):
        settings = get_settings()
        if settings.paper_only is not True:
            raise RuntimeError("Live trading is strictly forbidden.")

        self.api_key = api_key or settings.alpaca_api_key
        self.secret_key = secret_key or settings.alpaca_secret_key
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "Alpaca Paper API credentials not configured. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env."
            )

        from alpaca.trading.client import TradingClient

        # Hardcoded paper=True — real-money endpoint is never instantiated.
        self._client = TradingClient(
            api_key=self.api_key,
            secret_key=self.secret_key,
            paper=True,
        )

    def get_account_summary(self) -> dict[str, Any]:
        acct = self._client.get_account()
        return {
            "account_number": acct.account_number,
            "status": str(acct.status),
            "paper_mode": True,
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "portfolio_value": float(acct.portfolio_value),
            "daytrade_count": int(acct.daytrade_count or 0),
        }

    def get_positions(self) -> list[dict[str, Any]]:
        positions = self._client.get_all_positions()
        return [
            {
                "symbol": p.symbol,
                "asset_class": str(p.asset_class),
                "qty": float(p.qty),
                "avg_entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
                "unrealized_plpc": round(float(p.unrealized_plpc) * 100.0, 2),
            }
            for p in positions
        ]

    def submit_paper_market_order(
        self, symbol: str, qty: float, side: Literal["buy", "sell"] = "buy"
    ) -> dict[str, Any]:
        """Submit a paper-money market order (equities or OCC option symbol) with hard guardrails."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        settings = get_settings()
        clean_symbol = symbol.strip().upper()
        if not _SYMBOL_RE.match(clean_symbol):
            raise ValueError(f"Invalid ticker/option symbol format: '{symbol}'")

        allowed = settings.allowed_symbol_set
        if allowed and clean_symbol not in allowed:
            raise ValueError(
                f"Symbol '{clean_symbol}' is not in ALLOWED_SYMBOLS policy."
            )

        if not math.isfinite(qty) or qty <= 0 or qty > settings.max_paper_order_qty:
            raise ValueError(
                f"Order qty {qty} exceeds safety cap (0 < qty <= {settings.max_paper_order_qty})."
            )

        clean_side = side.strip().lower()
        if clean_side not in ("buy", "sell"):
            raise ValueError(f"Invalid order side '{side}'. Must be 'buy' or 'sell'.")

        order_side = OrderSide.BUY if clean_side == "buy" else OrderSide.SELL
        req = MarketOrderRequest(
            symbol=clean_symbol,
            qty=qty,
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        order = self._client.submit_order(req)
        return {
            "id": str(order.id),
            "symbol": order.symbol,
            "qty": str(order.qty),
            "side": str(order.side),
            "status": str(order.status),
            "paper_mode": True,
        }

    def list_option_contracts(
        self, underlying_symbol: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Query tradable Alpaca paper option contracts for an underlying ticker."""
        from alpaca.trading.requests import GetOptionContractsRequest

        req = GetOptionContractsRequest(
            underlying_symbols=[underlying_symbol.upper()],
            limit=limit,
        )
        resp = self._client.get_option_contracts(req)
        contracts = getattr(resp, "option_contracts", []) or []
        return [
            {
                "symbol": c.symbol,
                "name": c.name,
                "type": str(c.type),
                "strike_price": float(c.strike_price),
                "expiration_date": str(c.expiration_date),
                "open_interest": c.open_interest,
            }
            for c in contracts
        ]
