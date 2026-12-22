"""yfinance-backed market data with caching and graceful failures."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import settings
from .base import MarketDataAdapter, Quote

_INTRADAY_TTL = 10 * 60
_YEARLY_TTL = 24 * 60 * 60


class YFinanceAdapter(MarketDataAdapter):
    name = "yfinance"

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or settings.cache_dir
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._cache: dict[str, tuple[float, Quote]] = {}

    def _cache_key(self, metric: str, ticker: str, year: int | None = None) -> str:
        return f"{metric}:{ticker}:{year or ''}"

    def _connect_cache(self):
        connection = sqlite3.connect(self.cache_dir / "market_quotes.sqlite3", timeout=0.05)
        try:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS quotes (key TEXT PRIMARY KEY, stored_at REAL NOT NULL, payload TEXT NOT NULL)"
            )
        except Exception:
            connection.close()
            raise
        return connection

    def _cached(self, key: str, ttl: int) -> Quote | None:
        now = time.time()
        hit = self._cache.get(key)
        if hit:
            stored_at, quote = hit
            if 0 <= now - stored_at <= ttl:
                return quote
            self._cache.pop(key, None)
        try:
            with closing(self._connect_cache()) as db:
                row = db.execute("SELECT stored_at, payload FROM quotes WHERE key = ?", (key,)).fetchone()
            if row and 0 <= now - row[0] <= ttl:
                quote = Quote(**json.loads(row[1]))
                if quote.usable:
                    self._cache[key] = (row[0], quote)
                    return quote
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
            pass
        return None

    def _store(self, key: str, quote: Quote) -> Quote:
        if not quote.usable:
            return quote
        now = time.time()
        self._cache[key] = (now, quote)
        try:
            with closing(self._connect_cache()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO quotes (key, stored_at, payload) VALUES (?, ?, ?)",
                    (key, now, json.dumps(quote.to_dict())),
                )
        except (OSError, sqlite3.Error, ValueError, TypeError):
            pass
        return quote

    @staticmethod
    def _unavailable(company: dict, ticker: str, metric: str, reason: str) -> Quote:
        return Quote(
            ticker=ticker,
            metric=metric,
            status="unlisted" if company.get("listing_status") == "unlisted" else "unavailable",
            note=reason,
            source="yfinance",
            as_of=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _tickers(self, company: dict) -> list[str]:
        return list(company.get("tickers") or [])

    def _load_ticker(self, ticker: str):
        import yfinance as yf

        return yf.Ticker(ticker)

    def get_intraday(self, company: dict) -> Quote:
        tickers = self._tickers(company)
        if not tickers:
            return self._unavailable(
                company, "", "intraday_price", company.get("note") or "No public ticker available"
            )

        for ticker in tickers:
            key = self._cache_key("intraday", ticker)
            hit = self._cached(key, _INTRADAY_TTL)
            if hit:
                return hit
            for attempt in range(2):
                try:
                    obj = self._load_ticker(ticker)
                    hist = obj.history(period="5d", interval="1d", auto_adjust=False)
                    if hist is None or hist.empty:
                        break
                    closes = hist["Close"].dropna()
                    if closes.empty:
                        break
                    value = float(closes.iloc[-1])
                    as_of = str(closes.index[-1])
                    info: dict[str, Any] = {}
                    try:
                        info = obj.fast_info or {}
                    except Exception:  # noqa: BLE001
                        info = {}
                    if hasattr(info, "get"):
                        market_state = str(info.get("marketState", "")).upper()
                    else:
                        market_state = ""
                    delayed = market_state not in {"REGULAR", "OPEN"}
                    quote = Quote(
                        ticker=ticker,
                        metric="intraday_price",
                        value=round(value, 2),
                        currency=str(info.get("currency", "INR") if hasattr(info, "get") else "INR"),
                        unit="INR",
                        as_of=as_of,
                        period="latest available session",
                        delay_minutes=15 if delayed else 0,
                        source="Yahoo Finance (yfinance)",
                        status="delayed" if delayed else "ok",
                        note=(
                            "Market closed or outside regular hours; showing last available price"
                            if delayed
                            else "Latest available quote"
                        ),
                    )
                    return self._store(key, quote)
                except Exception as exc:  # noqa: BLE001
                    if attempt == 0:
                        time.sleep(0.5)
                    else:
                        reason = f"Price lookup failed for {ticker}: {type(exc).__name__}"
                        return self._store(key, self._unavailable(company, ticker, "intraday_price", reason))
        return self._unavailable(company, tickers[-1], "intraday_price", "No price data returned")

    def get_yearly_performance(self, company: dict, year: int) -> Quote:
        tickers = self._tickers(company)
        if not tickers:
            return self._unavailable(
                company, "", "yearly_return", company.get("note") or "No public ticker available"
            )

        for ticker in tickers:
            key = self._cache_key("yearly", ticker, year)
            hit = self._cached(key, _YEARLY_TTL)
            if hit:
                return hit
            for attempt in range(2):
                try:
                    obj = self._load_ticker(ticker)
                    hist = obj.history(
                        start=f"{year}-01-01", end=f"{year + 1}-01-01", interval="1d", auto_adjust=False
                    )
                    if hist is None or hist.empty or len(hist) < 2:
                        break
                    closes = hist["Close"].dropna()
                    if len(closes) < 2:
                        break
                    first, last = float(closes.iloc[0]), float(closes.iloc[-1])
                    if first <= 0:
                        break
                    change = (last / first - 1.0) * 100.0
                    quote = Quote(
                        ticker=ticker,
                        metric="yearly_return",
                        value=round(change, 2),
                        currency="INR",
                        unit="%",
                        as_of=str(hist.index[-1]),
                        period=f"{year}-01-01 to {year}-12-31",
                        delay_minutes=0,
                        source="Yahoo Finance (yfinance)",
                        status="ok",
                        note="Calendar-year price return, dividends excluded",
                    )
                    return self._store(key, quote)
                except Exception as exc:  # noqa: BLE001
                    if attempt == 0:
                        time.sleep(0.5)
                    else:
                        reason = f"History lookup failed for {ticker}: {type(exc).__name__}"
                        return self._store(key, self._unavailable(company, ticker, "yearly_return", reason))
        return self._unavailable(
            company, tickers[-1], "yearly_return", f"No trading history found for {year}"
        )
