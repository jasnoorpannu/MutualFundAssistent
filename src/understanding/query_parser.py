"""Natural-language query parsing into a structured request.

The parser is deliberately general: it extracts the entities and the shape of
the question rather than matching memorised sentences. Answers are rendered
from structured holdings data plus retrieved context.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from ..config import settings
from .entity_resolver import (
    CompanyMatch,
    _similarity,
    get_resolver,
    normalize,
    resolve_company_global,
    resolve_fund_houses_global,
)

_PRICE_SIGNALS = (
    "price",
    "intraday",
    "current",
    "live",
    "today",
    "now",
    "quote",
    "share price",
    "stock price",
    "cmp",
)
_YEARLY_SIGNALS = (
    "yearly",
    "annual",
    "historical",
    "return",
    "performance",
    "perform",
    "growth",
    "last year",
    "this year",
    "cagr",
)
_HOUSE_RANK_SIGNALS = (
    "best fund house",
    "best mutual fund house",
    "top fund house",
    "best performing fund house",
    "most profitable fund house",
    "highest returns fund house",
    "fund house with the best returns",
    "which fund house should i invest",
    "which fund house has the best",
    "fund house is best to invest",
    "most profits",
    "most profitable fund",
    "best returns",
)
_HOUSE_LIST_SIGNALS = (
    "stocks of each",
    "stocks of every",
    "companies of each",
    "companies of every",
    "by rank in each",
    "by rank of each",
    "in each fund house",
    "in every fund house",
    "of every fund house",
    "each fund house",
    "each house",
    "every fund house",
)


@dataclass
class ParsedQuery:
    raw: str
    intent: str
    fund_house: str | None = None
    houses: list[str] = field(default_factory=list)
    company: str | None = None
    companies: list[str] = field(default_factory=list)
    external_companies: list[str] = field(default_factory=list)
    company_candidates: list[str] = field(default_factory=list)
    company_matches: list[CompanyMatch] = field(default_factory=list)
    fund_category: str | None = None
    period: int | None = None
    years_back: int | None = None
    limit: int | None = None
    holdings_limit: int | None = None
    all_houses: bool = False
    needs_clarification: bool = False
    clarification: str | None = None
    trace: list[str] = field(default_factory=list)
    fund_name: str | None = None
    reference_turn: int | None = None


def _explicit_stock_price(text: str) -> bool:
    return bool(re.search(r"\b(?:stock|share)\s+prices?\b", text, re.IGNORECASE))


def _stock_price_subject(text: str) -> str | None:
    """Extract only unambiguous, explicitly written stock-price subjects."""
    patterns = (
        r"^\s*(?:what(?:'s| is)|tell me|show me|give me|find|check)\s+"
        r"(?:the\s+)?(.+?)(?:'s|’s)\s+(?:stock|share)\s+price\b",
        r"\b(?:stock|share)\s+price\s+(?:of|for)\s+(.+?)(?:\s*[?.!,]|$)",
        r"^\s*(.+?)(?:'s|’s)\s+(?:stock|share)\s+price\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            subject = match.group(1).strip(" \t\"'")
            words = normalize(subject).split()
            if (words and len(words) <= 8
                    and not re.search(r"\b(?:what|which|whose|stock|share|price|versus|vs)\b",
                                      subject, re.IGNORECASE)
                    and not re.search(r"\b(?:in|during|on)\s+(?:19|20)\d{2}\b", subject, re.IGNORECASE)):
                return subject
    return None


def _company_name_matches(name: str) -> list[CompanyMatch]:
    """Resolve the whole named entity, not an incidental catalogue substring."""
    normalized = normalize(name)
    resolver = get_resolver()
    source = resolver.alias_to_source.get(normalized)
    if source:
        return [resolver._match(source, 100.0, normalized)]
    matches = resolve_company_global(name, limit=8)
    generic = {"limited", "ltd", "company", "co", "corporation", "corp", "inc", "plc", "the", "and"}
    result = []
    for match in matches:
        alias = normalize(match.matched_alias)
        if match.score == 100:
            if alias == normalized:
                result.append(match)
        elif _similarity(normalized, alias) >= 85:
            shared = set(normalized.split()) & set(alias.split())
            if not shared or shared - generic:
                result.append(match)
    return result


_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_COUNT = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"


def _fund_research_requested(text: str) -> bool:
    """Recognize the complete multi-hop request, not an isolated subaction."""
    text = normalize(text)
    return bool(
        re.search(r"\bfunds?\b", text)
        and not re.search(r"\bfund houses?\b", text)
        and re.search(r"\b(?:rank(?:ing|ed)?|top|best|highest|leading)\b", text)
        and re.search(r"\b(?:nav|returns?|performance)\b", text)
        and re.search(r"\b(?:holdings?|constituents?|portfolio)\b", text)
        and re.search(r"\b(?:prices?|quotes?)\b", text)
        and (re.search(r"\b(?:stocks?|shares?|equity)\b", text)
             or re.search(r"\b(?:prices?|quotes?)\s+(?:of|for)\s+(?:the\s+|their\s+)?(?:holdings?|constituents?)\b", text))
    )


def _research_category(text: str) -> str | None:
    text = normalize(text)
    text = re.sub(r"\b(small|mid|large|multi|flexi)cap\b", r"\1 cap", text)
    matches = set(re.findall(r"\b(?:small|mid|large|multi|flexi)\s+cap\b|\belss\b", text))
    return next(iter(matches)) if len(matches) == 1 else None


def _research_limits(text: str) -> tuple[int | None, int | None]:
    text = normalize(text)
    def count(pattern: str) -> int | None:
        match = re.search(pattern, text)
        if not match:
            return None
        token = match.group(1)
        value = int(token) if token.isdecimal() else _COUNT_WORDS[token]
        return value if 1 <= value <= 100 else None

    funds = count(r"\b(?:top|first|best|highest)\s+(" + _COUNT
                  + r")\s+(?:(?:\w+)\s+){0,3}?funds?\b")
    holdings = count(r"\b(?:top\s+|first\s+|largest\s+|highest\s+)?(" + _COUNT
                     + r")\s+(?:(?:largest|biggest|top|highest|reported|disclosed|stock|stocks|share|equity)\s+){0,5}"
                     + r"(?:holdings?|constituents?|stocks?|shares?)\b")
    return funds, holdings


def _research_period(text: str) -> int | None:
    years = {int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", text)}
    if len(years) != 1:
        return None
    year = next(iter(years))
    return year if 1990 <= year <= datetime.now().year else None


def _detect_intent(norm: str) -> str:
    if _fund_research_requested(norm):
        return "fund_research"
    if (re.search(r"\b(?:fund houses?|amcs?)\b", norm)
            and (any(signal in norm for signal in _HOUSE_RANK_SIGNALS) or _house_rank_top_n(norm))):
        return "fund_house_rank"
    if any(signal in norm for signal in _HOUSE_LIST_SIGNALS):
        return "holdings_list"
    if any(signal in norm for signal in ("compare", " versus ", " vs ", "difference between")):
        return "compare"
    if any(signal in norm for signal in ("rank", "position", "at what rank", "where does")):
        return "rank"
    if any(
        signal in norm
        for signal in ("most holdings", "fewest holdings", "largest holdings", "smallest holdings")
    ):
        return "aggregate"
    if any(
        signal in norm
        for signal in (
            "common",
            "in both",
            "held by all",
            "held by every",
            "all 11",
            "overlap",
        )
    ):
        return "common_holdings"
    membership_patterns = (
        "which fund", "which amc", "which funds", "which houses",
        "fund houses that", "funds that", "who holds", "funds holding",
        "held by", "have ", "in their top", "in its top", "hold ",
    )
    if any(signal in norm for signal in membership_patterns) or re.search(r"\bholds?\b", norm):
        return "membership"
    if any(signal in norm for signal in ("top 25", "holdings", "portfolio", "list of stocks", "which stocks", "top stocks")):
        return "holdings_list"
    has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", norm))
    live_signal = any(signal in norm for signal in ("today", "current", "live", "now", "latest"))
    if has_year and not live_signal and any(
        signal in norm for signal in ("price", "return", "performance", "perform", "growth")
    ):
        return "yearly_performance"
    if any(signal in norm for signal in _PRICE_SIGNALS):
        return "price"
    if any(signal in norm for signal in _YEARLY_SIGNALS):
        return "yearly_performance"
    return "unknown"


def _house_rank_top_n(norm: str) -> bool:
    """Detect 'top/best/most N fund houses' phrasings for fund-house ranking."""
    return re.search(r"\b(?:top|best|most)\s+(\d{1,2})\s+(?:mutual )?fund houses?", norm) is not None


def _detect_period(norm: str) -> int | None:
    current = datetime.now().year
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", norm)]
    years = [y for y in years if 1990 <= y <= current]
    if years:
        return max(years)
    if "last year" in norm:
        return current - 1
    if "this year" in norm:
        return current
    return None


def _detect_years_back(norm: str) -> int | None:
    """Relative horizon for fund-house ranking questions, e.g. 'in 5 years'."""
    match = re.search(r"\b(\d{1,2})\s*years?\b", norm)
    if match:
        return int(match.group(1))
    if "last year" in norm:
        return 1
    return None


def _detect_limit(norm: str) -> int | None:
    match = re.search(r"\b(?:top|first)\s+(\d{1,2})\b", norm)
    if match:
        value = int(match.group(1))
        if 1 <= value <= 25:
            return value
    if "top ten" in norm or "first ten" in norm:
        return 10
    return None


def _remove_span(text: str, span: str) -> str:
    if not span:
        return text
    return re.compile(re.escape(span), flags=re.IGNORECASE).sub(" ", text, count=1)

def parse_query(raw: str) -> ParsedQuery:
    norm = normalize(raw)
    intent = _detect_intent(norm)
    subject = _stock_price_subject(raw)
    if _explicit_stock_price(raw) and intent not in {"price", "yearly_performance", "compare", "fund_research"}:
        intent = "price"
    trace = [f"intent={intent}"]

    # Resolve companies first so a fund-house alias that is part of a company
    # name (e.g. "HDFC" in "HDFC Bank", "SBI" the stock) is not mistaken for
    # the fund house being asked about.
    matches = _company_name_matches(subject) if subject and intent == "price" else resolve_company_global(raw, limit=8)
    if not subject and _explicit_stock_price(raw) and intent == "price":
        matches = []
    companies = [m.source_name for m in matches]
    external_companies = []
    if subject and intent == "price" and not matches:
        external_companies = [subject]
        companies = [subject]
    company = companies[0] if companies else None

    house_matches = resolve_fund_houses_global(raw)
    protect_company_names = intent not in {"holdings_list", "common_holdings"}
    if protect_company_names:
        # For rank questions the first named company is the subject; later
        # house-alias matches ("rank of HDFC Bank in SBI and Nippon") are houses.
        matches_to_protect = matches[:1] if intent == "rank" else matches
        protected = set()
        for match in matches_to_protect:
            if match.score >= 99:  # only exact company names protect their substrings
                for value in (match.matched_alias, match.source_name, match.canonical):
                    protected.add(normalize(value))
        house_matches = [
            match for match in house_matches
            if not any(normalize(match.matched_alias) in name for name in protected)
        ]

    named_houses = [match.fund_house for match in house_matches]
    fund_house: str | None = None
    houses: list[str] = []
    company_text = raw

    if named_houses:
        for match in house_matches:
            company_text = _remove_span(company_text, match.matched_alias)
    if named_houses and intent == "common_holdings":
        houses = named_houses
        trace.append(f"houses={houses}")
    elif named_houses and intent in {"holdings_list", "rank", "membership"}:
        fund_house = named_houses[0]
        houses = named_houses
        trace.append(f"fund_house={fund_house} houses={houses}")

    # Re-resolve on the text with fund-house names removed (for holdings_list
    # this avoids treating "SBI mutual fund" as the State Bank of India stock).
    stripped_matches = resolve_company_global(company_text, limit=8)
    if intent == "holdings_list" or (named_houses and not protect_company_names):
        matches = stripped_matches
        companies = [m.source_name for m in matches]
        company = companies[0] if companies else None

    # Drop shorter matches that are merely substrings of a longer match
    # ("L&T" inside "L&T Finance"), and house aliases used as rank context.
    kept: list = []
    for match in matches:
        alias = normalize(match.matched_alias)
        if any(
            alias != normalize(other.matched_alias)
            and alias in normalize(other.matched_alias)
            for other in matches
        ):
            continue
        if intent == "rank" and any(alias == normalize(h.matched_alias) for h in house_matches):
            continue
        kept.append(match)
    if kept:
        matches = kept
        companies = [m.source_name for m in matches]
        company = companies[0] if companies else None

    if matches:
        trace.append(
            f"companies={companies} (top alias={matches[0].matched_alias!r}, score={matches[0].score:.0f})"
        )

    period = _detect_period(norm)
    years_back = _detect_years_back(norm)
    limit = _detect_limit(norm)
    category = _research_category(raw) if intent == "fund_research" else None
    holdings_limit = None
    if intent == "fund_research":
        period = _research_period(raw)
        limit, holdings_limit = _research_limits(raw)
    if period:
        trace.append(f"period={period}")
    if years_back:
        trace.append(f"years_back={years_back}")
    if limit:
        trace.append(f"limit={limit}")

    # "Every fund" phrasing ("top 3 stocks of each fund", "top 4 by rank in each
    # fund house") means all houses: a holdings_list that spans every house.
    all_houses = any(signal in norm for signal in _HOUSE_LIST_SIGNALS) and not named_houses

    parsed = ParsedQuery(
        raw=raw,
        intent=intent,
        fund_house=fund_house,
        houses=houses,
        company=company,
        companies=companies,
        external_companies=external_companies,
        company_candidates=companies,
        company_matches=matches,
        fund_category=category,
        period=period,
        years_back=years_back,
        limit=limit,
        holdings_limit=holdings_limit,
        all_houses=all_houses,
        trace=trace,
    )

    # Clarify only on genuine fuzzy ambiguity, never when the user named
    # multiple companies explicitly (multi-company questions are supported).
    has_exact = any(match.score >= 100 for match in matches)
    if intent == "fund_research" and category is None:
        parsed.needs_clarification = True
        parsed.clarification = "Which one mutual fund category would you like to compare?"
    elif intent == "fund_research" and period is None:
        parsed.needs_clarification = True
        parsed.clarification = "Which calendar year should I use for the fund NAV returns?"
    elif intent != "fund_research" and not has_exact and len(matches) >= 2 and matches[1].score >= matches[0].score - 4 and matches[1].score >= 80:
        parsed.needs_clarification = True
        parsed.clarification = (
            "I found more than one matching company: "
            + ", ".join(m.canonical for m in matches[:3])
            + ". Which one do you mean?"
        )
    elif intent == "holdings_list" and fund_house is None and not all_houses:
        parsed.needs_clarification = True
        parsed.clarification = (
            "Which fund house do you mean? Available houses are: "
            + ", ".join(sorted(_all_house_names()))
            + "."
        )
    elif intent == "membership" and company is None:
        parsed.needs_clarification = True
        parsed.clarification = "Which company should I look for across the fund houses?"
    elif intent in {"price", "yearly_performance"} and company is None:
        parsed.needs_clarification = True
        parsed.clarification = "Which company do you mean?"
    elif intent == "rank" and company is None:
        parsed.needs_clarification = True
        parsed.clarification = "Which company's rank do you want, and in which fund house?"
    elif intent == "unknown" and company is None:
        parsed.needs_clarification = True
        parsed.clarification = (
            "What would you like to know - today's price, yearly performance, "
            "a company's rank, or a fund house's holdings?"
        )

    if parsed.needs_clarification:
        parsed.trace.append("clarification_required")
    return parsed


def _all_house_names() -> set[str]:
    rows = json.loads(settings.holdings_path.read_text(encoding="utf-8"))
    enabled = settings.enabled_fund_houses
    if enabled:
        return {row["fund_house"] for row in rows if row["fund_house"].lower() in enabled}
    return {row["fund_house"] for row in rows}
