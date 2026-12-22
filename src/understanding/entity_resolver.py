"""Resolve free-text company and fund-house names to catalogue entries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import settings
from ..ingestion.company_catalog import EXTRA_ALIASES, FUND_HOUSE_ALIASES

try:
    from rapidfuzz import fuzz

    _HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    _HAS_RAPIDFUZZ = False


STOP_TOKENS = {
    "what", "are", "the", "of", "price", "holdings", "holding", "fund", "funds",
    "mutual", "top", "stocks", "stock", "which", "houses", "house", "hold",
    "current", "yearly", "annual", "performance", "return", "today", "and",
    "for", "in", "on", "a", "is", "to", "share", "live", "intraday",
    "historical", "who", "their", "list", "disclosed", "show", "me", "about",
    "tell", "how", "did", "perform", "at", "trading", "it",
}


def normalize(text: str) -> str:
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fuzzy_allowed(window: str, alias: str, score: float) -> bool:
    """Reject fuzzy matches that only overlap on generic question words."""
    if len(window.split()) == 1 and len(alias.split()) == 1:
        return score >= 88
    if score < 85:
        return False
    shared = set(window.split()) & set(alias.split())
    return any(token not in STOP_TOKENS for token in shared)


def _similarity(a: str, b: str) -> float:
    if _HAS_RAPIDFUZZ:
        return float(fuzz.WRatio(a, b))
    return 100.0 * SequenceMatcher(None, a, b).ratio()


@dataclass(frozen=True)
class CompanyMatch:
    source_name: str
    canonical: str
    score: float
    matched_alias: str
    tickers: tuple[str, ...]
    listing_status: str


@dataclass(frozen=True)
class FundHouseMatch:
    fund_house: str
    score: float
    matched_alias: str


class EntityResolver:
    def __init__(self, companies_path: Path | None = None):
        self.companies = json.loads(
            (companies_path or settings.companies_path).read_text(encoding="utf-8")
        )
        self.by_source = {item["source_name"]: item for item in self.companies}
        self.alias_to_source: dict[str, str] = {}
        for item in self.companies:
            names = [item["source_name"], item["canonical"], *item["aliases"]]
            for name in names:
                norm = normalize(name)
                if norm:
                    self.alias_to_source.setdefault(norm, item["source_name"])
        for alias, source in EXTRA_ALIASES.items():
            if source in self.by_source:
                self.alias_to_source.setdefault(normalize(alias), source)

        self.house_names = {item["fund_house"] for item in self._load_holdings()}
        self.house_alias_to_name: dict[str, str] = {}
        for house in self.house_names:
            self.house_alias_to_name[normalize(house)] = house
        for alias, house in FUND_HOUSE_ALIASES.items():
            self.house_alias_to_name.setdefault(normalize(alias), house)

    def _load_holdings(self) -> list[dict]:
        return json.loads(settings.holdings_path.read_text(encoding="utf-8"))

    def _windows(self, query_norm: str) -> list[str]:
        tokens = query_norm.split()
        windows: list[str] = []
        for size in range(min(6, len(tokens)), 0, -1):
            for start in range(len(tokens) - size + 1):
                windows.append(" ".join(tokens[start : start + size]))
        return windows

    def resolve_company(self, query: str, limit: int = 3) -> list[CompanyMatch]:
        norm = normalize(query)
        windows = self._windows(norm)
        found: dict[str, CompanyMatch] = {}

        # Exact alias/phrase matches first (highest precision).
        for window in windows:
            source = self.alias_to_source.get(window)
            if source:
                found.setdefault(source, self._match(source, 100.0, window))
        if found:
            return sorted(found.values(), key=lambda m: -m.score)[:limit]

        # Fuzzy fallback over query windows.
        for window in windows:
            if len(window) < 4:
                continue
            candidates: list[tuple[float, str, str]] = []
            for alias, source in self.alias_to_source.items():
                if len(alias) < 4:
                    continue
                score = _similarity(window, alias)
                if _fuzzy_allowed(window, alias, score):
                    candidates.append((score, alias, source))
            if candidates:
                best_score, best_alias, source = max(candidates, key=lambda item: item[0])
                existing = found.get(source)
                if existing is None or best_score > existing.score:
                    found[source] = self._match(source, best_score, best_alias)

        return sorted(found.values(), key=lambda m: -m.score)[:limit]

    def _match(self, source: str, score: float, alias: str) -> CompanyMatch:
        item = self.by_source[source]
        return CompanyMatch(
            source_name=source,
            canonical=item["canonical"],
            score=score,
            matched_alias=alias,
            tickers=tuple(item["tickers"]),
            listing_status=item["listing_status"],
        )

    def resolve_fund_house(self, query: str) -> FundHouseMatch | None:
        norm = normalize(query)
        for window in self._windows(norm):
            if window in self.house_alias_to_name:
                return FundHouseMatch(self.house_alias_to_name[window], 100.0, window)
        if any(token in norm for token in ("which fund", "fund houses", "which amc", "who holds")):
            return None
        best: FundHouseMatch | None = None
        for alias, house in self.house_alias_to_name.items():
            if len(alias) < 4:
                continue
            score = _similarity(norm, alias)
            if _fuzzy_allowed(norm, alias, score) and (best is None or score > best.score):
                best = FundHouseMatch(house, score, alias)
        return best

    def resolve_fund_houses(self, query: str, limit: int = 5) -> list[FundHouseMatch]:
        """Return all explicitly named fund houses (no fuzzy guessing)."""
        norm = normalize(query)
        found: dict[str, FundHouseMatch] = {}
        for window in self._windows(norm):
            house = self.house_alias_to_name.get(window)
            if house:
                found.setdefault(house, FundHouseMatch(house, 100.0, window))
        return sorted(found.values(), key=lambda item: -item.score)[:limit]

    def houses_for_company(self, source_name: str) -> list[str]:
        return list(self.by_source[source_name]["fund_houses"])

    def company_record(self, source_name: str) -> dict:
        return self.by_source[source_name]


_resolver: EntityResolver | None = None


def get_resolver() -> EntityResolver:
    global _resolver
    if _resolver is None:
        _resolver = EntityResolver()
    return _resolver


def resolve_company_global(query: str, limit: int = 3) -> list[CompanyMatch]:
    return get_resolver().resolve_company(query, limit=limit)


def resolve_fund_house_global(query: str) -> FundHouseMatch | None:
    return get_resolver().resolve_fund_house(query)


def resolve_fund_houses_global(query: str, limit: int = 5) -> list[FundHouseMatch]:
    return get_resolver().resolve_fund_houses(query, limit=limit)
