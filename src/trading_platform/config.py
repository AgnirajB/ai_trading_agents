"""Configuration and hard safety guardrails for the paper trading platform."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file.

    SAFETY INVARIANT: `paper_only` is permanently True. Live trading endpoints
    are blocked at the configuration and broker adapter layers.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Hard-locked paper trading flag (cannot be set to False)
    paper_only: Literal[True] = True

    # Alpaca Paper Trading credentials
    alpaca_api_key: str = Field(default="", alias="ALPACA_API_KEY")
    alpaca_secret_key: str = Field(default="", alias="ALPACA_SECRET_KEY")

    # Data provider preference
    data_provider: Literal["auto", "yfinance", "alpaca"] = Field(
        default="auto", alias="DATA_PROVIDER"
    )

    # Optional LLM configuration for the Multi-Agent AI Committee
    llm_provider: Literal["mock", "gemini", "openai", "anthropic", "ollama"] = Field(
        default="mock", alias="LLM_PROVIDER"
    )
    llm_model: str = Field(default="", alias="LLM_MODEL")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )

    # API & Paper Execution Security Controls
    api_auth_token: str = Field(default="", alias="API_AUTH_TOKEN")
    max_paper_order_qty: float = Field(default=500.0, alias="MAX_PAPER_ORDER_QTY")
    allowed_symbols: str = Field(default="", alias="ALLOWED_SYMBOLS")

    # Deterministic risk defaults
    default_initial_capital: float = Field(
        default=100_000.0, alias="DEFAULT_INITIAL_CAPITAL"
    )
    max_position_pct: float = Field(default=0.20, alias="MAX_POSITION_PCT")
    max_portfolio_drawdown_pct: float = Field(
        default=0.15, alias="MAX_PORTFOLIO_DRAWDOWN_PCT"
    )
    default_stop_loss_pct: float = Field(default=0.08, alias="DEFAULT_STOP_LOSS_PCT")
    default_commission_per_share: float = Field(
        default=0.0, alias="DEFAULT_COMMISSION_PER_SHARE"
    )
    default_slippage_bps: float = Field(default=5.0, alias="DEFAULT_SLIPPAGE_BPS")

    @field_validator("paper_only")
    @classmethod
    def enforce_paper_only(cls, v: bool) -> Literal[True]:
        if v is not True:
            raise ValueError(
                "Live trading is strictly prohibited. `paper_only` must always be True."
            )
        return True

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, v: str) -> str:
        url = v.strip()
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("OLLAMA_BASE_URL must start with http:// or https://")
        return url

    @property
    def allowed_symbol_set(self) -> set[str]:
        if not self.allowed_symbols.strip():
            return set()
        return {s.strip().upper() for s in self.allowed_symbols.split(",") if s.strip()}

    @property
    def has_alpaca_credentials(self) -> bool:
        return bool(self.alpaca_api_key.strip() and self.alpaca_secret_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
