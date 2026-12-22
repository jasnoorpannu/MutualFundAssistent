"""Deterministic answer rendering and holdings-based calculations."""

from __future__ import annotations

from datetime import datetime

from ..config import settings
from ..market.base import Quote
from ..understanding.query_parser import ParsedQuery


def _fund_rank_text(data: dict) -> str:
    label = (f"Calendar-year {data['calendar_year']}" if data.get("period_kind") == "calendar"
             else f"Trailing {data['years']}-year cumulative")
    lines = [
        f"{label} historical NAV returns — {data['category']}, direct growth plans.",
        "Past returns do not predict future returns; this is not an investment recommendation.",
        "Only currently active schemes are compared; this introduces survivorship bias.",
        f"Requested period: {data['start_target']} to {data['end_target']}.",
    ]
    if data["ranked"]:
        for index, item in enumerate(data["ranked"], 1):
            lines.append(
                f"{index}. {item['name']} ({item['scheme_code']}) — {item['return_pct']:.2f}% "
                f"({item['start_date']} to {item['end_date']})."
            )
    else:
        lines.append("No schemes had sufficient comparable NAV history.")
    lines.append(f"Compared {data['total'] - len(data['excluded'])} of {data['total']} schemes; "
                 f"{len(data['excluded'])} excluded. See --context for NAVs and exclusion reasons.")
    return "\n".join(lines)


def _fund_research_text(evidence: dict) -> str:
    ranking = evidence["ranking"]
    label = (f"Calendar-year {ranking['calendar_year']}" if ranking.get("period_kind") == "calendar"
             else f"Trailing {ranking['years']}-year")
    lines = [
        f"{label} NAV returns — {ranking['category']}, direct growth plans.",
        f"Requested ranking period: {ranking['start_target']} to {ranking['end_target']}.",
        "Latest disclosed portfolios and latest available stock prices may be from different dates than the ranking period.",
        "Only currently active schemes are compared (survivorship bias). Past returns do not predict future returns.",
        f"Compared {ranking['total'] - len(ranking['excluded'])} of {ranking['total']} schemes; "
        f"{len(ranking['excluded'])} excluded. See --context for details.",
    ]
    if not evidence["funds"]:
        lines.append("No schemes had sufficient comparable NAV history.")
    for index, group in enumerate(evidence["funds"], 1):
        fund = group["fund"]
        lines.append(f"\n{index}. {fund['name']} ({fund['scheme_code']}) — NAV return "
                     f"{fund['return_pct']:.2f}% ({fund['start_date']} to {fund['end_date']}).")
        if group.get("error"):
            lines.append(f"   Portfolio unavailable: {group['error']}")
            continue
        lines.append(f"   Portfolio as of {group['portfolio']['as_of']}:")
        if len(group["holdings"]) < evidence["requested_holdings"]:
            lines.append(f"   Only {len(group['holdings'])} holdings were available; "
                         f"{evidence['requested_holdings']} were requested.")
        for item in group["holdings"]:
            if item.get("quote"):
                value = _format_quote(Quote(**item["quote"]))
            else:
                value = f"Price unavailable: {item.get('error') or 'no quote'}."
            lines.append(f"   - {item['company']} ({item['weight_pct']:.2f}%): {value}")
    return "\n".join(lines)


def _make_citations(contexts: list[dict], quotes: list[Quote], market_inputs: list[dict] | None = None) -> list[str]:
    pages = sorted({int(c["source_page"]) for c in contexts
                    if not c["metadata"].get("filename") and str(c.get("source_page", "")).isdigit()})
    citations = [f"PDF page {p}" for p in pages]
    uploads = sorted({(c["metadata"]["filename"], c["metadata"]["document_id"], c["source_page"])
                      for c in contexts if c["metadata"].get("filename")})
    citations.extend(f"{name}, page {page} (SHA-256 {digest})" for name, digest, page in uploads)
    if market_inputs:
        for item, quote in zip(market_inputs, quotes):
            citations.append(f"{item['company']} ({item['year']}): {quote.source or 'Market data'} "
                             f"({quote.ticker or 'no ticker'}, {quote.period or 'period unavailable'}, "
                             f"{quote.status}, as of {quote.as_of or 'unknown'})")
    else:
        for quote in quotes:
            citations.append(f"{quote.source or 'Market data'} ({quote.ticker or 'no ticker'}, {quote.period or quote.metric}, {quote.status}, as of {quote.as_of or 'unknown'})")
    return citations


def _format_quote(quote: Quote) -> str:
    if not quote.usable:
        return (
            f"Market data is unavailable for {quote.ticker or 'this company'}: {quote.note}. "
            "No price or return is being reported."
        )
    value = quote.value
    if value is None:
        return "Market data is unavailable."
    number = f"{value:,.2f}"
    if quote.unit == "%":
        amount = f"{number}%"
    elif quote.currency == "INR":
        amount = f"₹{number} INR"
    else:
        amount = f"{number} {quote.currency}"
    parts = [f"{amount} ({quote.period})"]
    details = []
    if quote.as_of:
        details.append(f"as of {quote.as_of}")
    if quote.source:
        details.append(f"source {quote.source}")
    if quote.delay_minutes:
        details.append(f"delayed by about {quote.delay_minutes} min")
    return "; ".join(parts + details) + "."


def _pages_for_company(company: str, resolver) -> str:
    return ", ".join(str(p) for p in resolver.company_record(company)["source_pages"])


def _document_membership(company: str, resolver, holdings: list[dict]) -> str:
    record = resolver.company_record(company)
    houses = record["fund_houses"]
    if not houses:
        return "The source document does not list this company."
    return (
        f"The source document lists it among the top 25 holdings of {', '.join(houses)} "
        f"(PDF page {_pages_for_company(company, resolver)})."
    )


def _holdings_block(house: str, holdings: list[dict], limit: int | None = None) -> str:
    rows = sorted(
        [r for r in holdings if r["fund_house"] == house],
        key=lambda r: r["rank"],
    )
    if limit:
        rows = rows[:limit]
        label = f"top {limit}"
    else:
        label = "top 25"
    listing = ", ".join(f"{r['rank']}. {r['company']}" for r in rows)
    pages = sorted({r["source_page"] for r in rows})
    return (
        f"According to the supplied AMC disclosure (October 2026), {house}'s {label} "
        f"disclosed equity holdings are: {listing}. [PDF page {', '.join(str(p) for p in pages)}]"
    )


def _rank_block(parsed: ParsedQuery, holdings: list[dict], resolver) -> str:
    selected_houses = parsed.houses or ([parsed.fund_house] if parsed.fund_house else [])
    parts = []
    for company in parsed.companies:
        record = resolver.company_record(company)
        rows = [r for r in holdings if r["company"] == company]
        if selected_houses:
            rows = [r for r in rows if r["fund_house"] in selected_houses]
        if not rows:
            parts.append(f"{record['canonical']} is not listed in the selected holdings.")
            continue
        entries = ", ".join(
            f"rank {r['rank']} in {r['fund_house']} (PDF page {r['source_page']})"
            for r in sorted(rows, key=lambda r: r["rank"])
        )
        parts.append(f"{record['canonical']} is {entries}.")
    return " ".join(parts)


def _membership_block(parsed: ParsedQuery, resolver) -> str:
    parts = []
    for company in parsed.companies:
        record = resolver.company_record(company)
        houses = record["fund_houses"]
        source = f"[PDF page {_pages_for_company(company, resolver)}]"
        if parsed.fund_house:
            held = parsed.fund_house in houses
            verdict = (
                f"Yes — {record['canonical']} is among {parsed.fund_house}'s top 25 disclosed holdings"
                if held
                else f"No — {record['canonical']} is not among {parsed.fund_house}'s top 25 disclosed holdings"
            )
            parts.append(f"{verdict}. {source}")
        else:
            parts.append(
                f"{record['canonical']} appears in the top 25 disclosed holdings of the "
                f"following fund houses: {', '.join(houses) if houses else 'none'} {source}."
            )
    return " ".join(parts)


def _aggregate_block(parsed: ParsedQuery, holdings: list[dict]) -> str:
    counts: dict[str, int] = {}
    for row in holdings:
        counts[row["fund_house"]] = counts.get(row["fund_house"], 0) + 1
    maximum, minimum = max(counts.values()), min(counts.values())
    pages = sorted({row["source_page"] for row in holdings})
    return (
        f"According to the supplied document (October 2026), each of the {len(counts)} fund houses "
        f"discloses {maximum} holdings in this dataset (minimum {minimum}). "
        f"[PDF page {', '.join(str(p) for p in pages)}]"
    )


def _common_companies(parsed: ParsedQuery, holdings: list[dict]) -> tuple[str, list[str]]:
    by_house: dict[str, set[str]] = {}
    for row in holdings:
        by_house.setdefault(row["fund_house"], set()).add(row["company"])

    enabled = settings.enabled_fund_houses
    if enabled:
        by_house = {h: names for h, names in by_house.items() if h.lower() in enabled}

    if len(parsed.houses) >= 2:
        houses = [h for h in parsed.houses if h in by_house]
        if len(houses) < 2:
            return "the selected fund houses", []
        return " and ".join(houses), sorted(set.intersection(*(by_house[h] for h in houses)))
    houses = sorted(by_house)
    return f"all {len(houses)} fund houses", sorted(set.intersection(*by_house.values())) if houses else []


def _common_block(parsed: ParsedQuery, holdings: list[dict], resolver) -> str:
    label, ordered = _common_companies(parsed, holdings)
    return (
        f"According to the supplied document (October 2026), the companies appearing in "
        f"the top 25 disclosed holdings of {label} are: "
        + (", ".join(ordered) if ordered else "none")
        + "."
    )


def _quote_block(companies: list[str], quotes: list[Quote], resolver, yearly: bool) -> str:
    label = "Calendar-year price return" if yearly else "Latest available price"
    lines = [f"{label}:"]
    for company, quote in zip(companies, quotes):
        record = resolver.company_record(company)
        lines.append(f"  - {record['canonical']} ({quote.ticker or 'no ticker'}): {_format_quote(quote)}")
    return "\n".join(lines)


def _general_block(parsed: ParsedQuery, holdings: list[dict], quotes: list[Quote], resolver, contexts: list[dict]) -> str:
    """Grounded summary for question shapes without a dedicated renderer."""
    parts: list[str] = []
    for company in parsed.companies:
        record = resolver.company_record(company)
        rows = [r for r in holdings if r["company"] == company]
        rank_note = ", ".join(
            f"rank {r['rank']} in {r['fund_house']}" for r in sorted(rows, key=lambda r: r["rank"])
        )
        parts.append(
            f"{record['canonical']} appears in the top 25 holdings of "
            f"{', '.join(record['fund_houses']) or 'no fund house'}"
            + (f" ({rank_note})" if rank_note else "")
            + f" [PDF page {_pages_for_company(company, resolver)}]."
        )
    if quotes:
        parts.append(_quote_block(parsed.companies, quotes, resolver, parsed.intent == "yearly_performance"))
    if parsed.fund_house and not parsed.companies:
        parts.append(_holdings_block(parsed.fund_house, holdings, parsed.limit))
    if not parts and contexts:
        parts.append("Relevant source excerpts (not a generated answer): " + " ".join(
            f"[{c['metadata'].get('filename', 'PDF')}, page {c['source_page']}] {c['text']}"
            for c in contexts[:3]))
    return " ".join(parts) if parts else "I could not answer that from the supplied document and market data."


def _fund_house_rank_block(parsed, holdings, adapter, resolver) -> tuple[str, list[Quote], list[dict]]:
    """Calculate the equal-observation proxy from completed calendar years."""
    years = list(range(datetime.now().year - (parsed.years_back or 1), datetime.now().year))
    by_house: dict[str, list[dict]] = {}
    for row in holdings:
        by_house.setdefault(row["fund_house"], []).append(row)
    cache: dict[tuple[str, int], Quote] = {}
    inputs: list[dict] = []
    ranked = []
    coverage = []
    for house in sorted(by_house):
        rows = sorted(by_house[house], key=lambda row: row["rank"])[:5]
        values = []
        missing = []
        for row in rows:
            record = resolver.company_record(row["company"])
            canonical = record.get("canonical") or row["company"]
            for year in years:
                key = (canonical, year)
                if key not in cache:
                    quote = adapter.get_yearly_performance(record, year)
                    cache[key] = quote
                    inputs.append({"company": canonical, "year": year, "quote": quote.to_dict()})
                quote = cache[key]
                if quote.usable:
                    values.append(quote.value)
                else:
                    missing.append(f"{canonical} {year} ({quote.status}: {quote.note})")
        expected = len(rows) * len(years)
        coverage.append(f"{house}: {len(values)}/{expected} observations" +
                        (f"; failed/unlisted: {', '.join(missing)}" if missing else ""))
        if values:
            ranked.append((sum(values) / len(values), house, len(values), expected))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    header = (f"Unweighted historical stock-return proxy for {', '.join(map(str, years))}: "
              "equal-weight arithmetic mean per available company-year observation of the five highest-ranked "
              "disclosed holdings per house (or all if fewer). Yahoo calendar-year price return uses first/last "
              "available close; dividends excluded. Based on the October 2026 holdings snapshot: this is not "
              "fund profit, actual fund performance, a historical portfolio, or a recommendation. "
              "The snapshot creates a look-ahead/snapshot mismatch; portfolio weights are missing.")
    if ranked:
        selected = ranked[:parsed.limit or 1]
        label = f"Top {len(selected)} fund houses" if parsed.limit else "Best fund house"
        result = label + ": " + " ".join(
            f"{index}. {house} - {average:.2f}% ({count}/{expected} observations)."
            for index, (average, house, count, expected) in enumerate(selected, 1))
    else:
        result = "No fund house has usable observations; none qualify."
    warning = "Incomplete coverage limits comparisons. " if any(
        count != expected for _, _, count, expected in ranked
    ) or len(ranked) != len(by_house) else ""
    return " ".join([header, result, warning + "Coverage: " + "; ".join(coverage) + "."]), list(cache.values()), inputs


def _each_house_holdings_block(holdings: list[dict], limit: int | None = None) -> str:
    """Top-N holdings of every fund house, for 'each fund'/'each house' questions."""
    by_house: dict[str, list[dict]] = {}
    for row in holdings:
        by_house.setdefault(row["fund_house"], []).append(row)
    n = limit or 25
    parts = []
    for house in sorted(by_house):
        rows = sorted(by_house[house], key=lambda r: r["rank"])[:n]
        listing = ", ".join(f"{r['rank']}. {r['company']}" for r in rows)
        pages = sorted({r["source_page"] for r in rows})
        parts.append(f"{house}: {listing} [PDF page {', '.join(str(p) for p in pages)}]")
    return (
        f"According to the supplied AMC disclosure (October 2026), "
        f"top {n} disclosed equity holdings of each fund house: " + "; ".join(parts)
    )


def render_template(
    parsed: ParsedQuery,
    contexts: list[dict],
    quotes: list[Quote],
    holdings: list[dict],
    resolver,
    ranking: str = "",
) -> str:
    if parsed.needs_clarification:
        return parsed.clarification or "Could you clarify?"

    if parsed.intent == "fund_house_rank":
        return ranking

    if parsed.intent == "holdings_list" and parsed.fund_house:
        return _holdings_block(parsed.fund_house, holdings, parsed.limit)

    if parsed.intent == "holdings_list" and parsed.all_houses:
        return _each_house_holdings_block(holdings, parsed.limit)

    if parsed.intent == "rank" and parsed.companies:
        return _rank_block(parsed, holdings, resolver)

    if parsed.intent == "common_holdings":
        return _common_block(parsed, holdings, resolver)

    if parsed.intent == "aggregate":
        return _aggregate_block(parsed, holdings)

    if parsed.intent == "membership" and parsed.companies:
        return _membership_block(parsed, resolver)

    if parsed.intent in {"price", "yearly_performance"} and len(parsed.companies) == 1:
        record = resolver.company_record(parsed.companies[0])
        quote = quotes[0]
        label = (
            "Latest available price"
            if parsed.intent == "price"
            else f"Calendar-year {parsed.period or 2025} price return"
        )
        return (
            f"{label}: {record['canonical']} ({quote.ticker or 'no ticker'}) - "
            f"{_format_quote(quote)} "
            + _document_membership(parsed.companies[0], resolver, holdings)
        )

    if parsed.intent in {"price", "yearly_performance", "compare"} and len(parsed.companies) >= 2:
        yearly = parsed.intent == "yearly_performance" or parsed.period is not None
        return _quote_block(parsed.companies, quotes, resolver, yearly)

    return _general_block(parsed, holdings, quotes, resolver, contexts)
