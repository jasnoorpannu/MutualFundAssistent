"""Deterministic market adapter for tests and offline evaluation."""

from __future__ import annotations

from datetime import datetime, timezone

from .base import MarketDataAdapter, Quote


class MockAdapter(MarketDataAdapter):
    name = "mock"

    def __init__(
        self,
        intraday: dict[str, float] | None = None,
        yearly: dict[str, float] | None = None,
        fail: bool = False,
    ):
        self.intraday = intraday or {}
        self.yearly = yearly or {}
        self.fail = fail

    def _stamp(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def get_intraday(self, company: dict) -> Quote:
        ticker = (company.get("tickers") or [""])[0]
        if self.fail:
            return Quote(ticker, "intraday_price", status="unavailable", note="simulated API failure", source="mock")
        if company.get("listing_status") == "unlisted" or not company.get("tickers"):
            return Quote(
                ticker,
                "intraday_price",
                status="unlisted",
                note=company.get("note") or "Not publicly listed; no market price",
                source="mock",
            )
        value = self.intraday.get(company["source_name"], self.intraday.get(ticker, 100.0))
        return Quote(
            ticker=ticker,
            metric="intraday_price",
            value=float(value),
            unit="INR",
            as_of=self._stamp(),
            period="latest available session",
            delay_minutes=15,
            source="mock",
            status="delayed",
            note="Deterministic test data; delayed by 15 minutes",
        )

    def get_yearly_performance(self, company: dict, year: int) -> Quote:
        ticker = (company.get("tickers") or [""])[0]
        if self.fail:
            return Quote(ticker, "yearly_return", status="unavailable", note="simulated API failure", source="mock")
        if company.get("listing_status") == "unlisted" or not company.get("tickers"):
            return Quote(
                ticker,
                "yearly_return",
                status="unlisted",
                note=company.get("note") or "Not publicly listed; no market price",
                source="mock",
            )
        value = self.yearly.get(company["source_name"], self.yearly.get(ticker, 12.5))
        return Quote(
            ticker=ticker,
            metric="yearly_return",
            value=float(value),
            unit="%",
            as_of=self._stamp(),
            period=f"{year}-01-01 to {year}-12-31",
            source="mock",
            status="ok",
            note="Deterministic test data",
        )
