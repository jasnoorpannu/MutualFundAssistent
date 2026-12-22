"""Adapter factory."""

from __future__ import annotations

from ..config import settings
from .base import MarketDataAdapter
from .mock_adapter import MockAdapter
from .yfinance_adapter import YFinanceAdapter


def get_adapter(name: str | None = None) -> MarketDataAdapter:
    choice = (name or settings.market_adapter).lower()
    if choice in {"yfinance", "yahoo"}:
        return YFinanceAdapter()
    if choice == "mock":
        return MockAdapter()
    raise ValueError(f"Unknown market adapter: {choice!r}")
