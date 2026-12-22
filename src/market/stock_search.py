"""Resolve Indian equities against Yahoo Finance search results.

Search results establish ticker identity only; prices are obtained separately by
market data adapters.  Failed searches are never cached.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import yfinance as yf


class StockSearchError(Exception):
    """A stock could not be reliably resolved from Yahoo Finance."""


class StockSearchAmbiguous(StockSearchError):
    """More than one distinct security matches the requested company."""


def _normalise_name(value: str) -> str:
    words = re.findall(r"[\w]+", value.casefold(), flags=re.UNICODE)
    if words and words[-1] in {"limited", "ltd"}:
        words.pop()
    return " ".join(words)


class StockSearch:
    """Find exact company-name or ticker matches in Yahoo's equity search.

    ``search`` can be injected in tests and must accept the query string and
    return a yfinance Search-like object with a ``quotes`` attribute. A list of
    quote dictionaries is also accepted.
    """

    def __init__(self, search: Callable[[str], Any] | None = None) -> None:
        self._search = search if search is not None else yf.Search

    def resolve(self, name: str) -> dict:
        query = name.strip()
        if not query or not _normalise_name(query):
            raise StockSearchError("A company name or ticker is required for stock search.")
        query_name = _normalise_name(query)
        query_ticker = query.upper()
        matches: dict[str, dict] = {}
        # Yahoo search may omit results when a legal suffix is abbreviated.
        # Broaden the search term, but still require the full normalized name.
        shorter = re.sub(r"\s+(?:limited|ltd)\.?\s*$", "", query, flags=re.IGNORECASE)
        terms = [query] if shorter == query else [query, shorter]
        for term in terms:
            try:
                result = self._search(term)
                quotes = result if isinstance(result, list) else result.quotes
            except Exception as exc:
                raise StockSearchError(
                    f"Yahoo Finance stock search failed for {query!r}: {exc}. "
                    "Check your connection and try again."
                ) from exc
            if not isinstance(quotes, list):
                raise StockSearchError(f"Yahoo Finance returned invalid search results for {query!r}.")
            for quote in quotes:
                if not isinstance(quote, dict) or str(quote.get("quoteType", "")).upper() != "EQUITY":
                    continue
                symbol = quote.get("symbol")
                if not isinstance(symbol, str):
                    continue
                symbol = symbol.upper().strip()
                if not symbol.endswith((".NS", ".BO")) or not symbol.rsplit(".", 1)[0]:
                    continue
                names = [quote.get("longname"), quote.get("shortname")]
                names = [value.strip() for value in names if isinstance(value, str) and value.strip()]
                ticker_match = query_ticker in {symbol, symbol.rsplit(".", 1)[0]}
                name_match = any(_normalise_name(value) == query_name for value in names)
                if ticker_match or name_match:
                    matches.setdefault(symbol, quote)
            if matches:
                break
        # Yahoo may include an NSE block-deal series alongside its ordinary
        # listing. Prefer the ordinary symbol only when both were exact matches;
        # an explicitly requested block-deal ticker remains selectable.
        for symbol in list(matches):
            if symbol.endswith("-BL.NS") and symbol[:-6] + ".NS" in matches:
                if query_ticker not in {symbol, symbol[:-3]}:
                    del matches[symbol]

        if not matches:
            raise StockSearchError(
                f"No exact NSE or BSE equity match found on Yahoo Finance for {query!r}. "
                "Check the company name or specify its exchange ticker."
            )

        # A single NSE and BSE listing may represent the same company.  Do not
        # collapse multiple securities on one exchange, or listings whose names
        # do not establish that they are the same company.
        ordered = sorted(matches, key=lambda symbol: (not symbol.endswith(".NS"), symbol))
        if len(ordered) > 1:
            exchanges = [symbol.rsplit(".", 1)[1] for symbol in ordered]
            common_names = None
            for symbol in ordered:
                quote = matches[symbol]
                names = {
                    _normalise_name(value)
                    for value in (quote.get("longname"), quote.get("shortname"))
                    if isinstance(value, str) and _normalise_name(value)
                }
                common_names = names if common_names is None else common_names & names
            if len(set(exchanges)) != len(exchanges) or not common_names:
                raise StockSearchAmbiguous(
                    f"Multiple Yahoo Finance equities match {query!r}: {', '.join(ordered)}. "
                    "Please specify an exact ticker."
                )

        primary = matches[ordered[0]]
        canonical = next(
            (value.strip() for value in (primary.get("longname"), primary.get("shortname"))
             if isinstance(value, str) and value.strip()),
            ordered[0],
        )
        metadata = [
            {
                "symbol": symbol,
                "exchange": matches[symbol].get("exchange"),
                "exchange_name": matches[symbol].get("exchDisp"),
                "short_name": matches[symbol].get("shortname"),
                "long_name": matches[symbol].get("longname"),
                "quote_type": matches[symbol].get("quoteType"),
            }
            for symbol in ordered
        ]
        return {
            "source_name": query,
            "canonical": canonical,
            "tickers": ordered,
            "search_source": "Yahoo Finance Search",
            "matched_name": canonical,
            "exchange": primary.get("exchange"),
            "aliases": [],
            "listing_status": "listed",
            "search_metadata": metadata,
        }
