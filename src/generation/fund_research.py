"""Gather disclosed fund holdings and current quotes for a NAV ranking."""

from ..market.fund_holdings import FundHoldingsError
from ..market.stock_search import StockSearchError, _normalise_name


def research(ranking: dict, holdings_provider, stock_search, adapter, holdings_limit: int) -> dict:
    """Enrich each ranked fund without discarding unavailable evidence.

    Portfolio data is retained as returned by the provider, including its
    disclosure date and source. The quote cache is local to this research call;
    only identical normalized company names are reused, so similar but
    distinct securities are not conflated.
    """
    companies = {}
    funds = []
    for fund in ranking["ranked"]:
        entry = {"fund": fund, "portfolio": None, "holdings": [], "error": None}
        funds.append(entry)
        try:
            portfolio = holdings_provider.top(fund["name"], holdings_limit)
        except FundHoldingsError as exc:
            entry["error"] = str(exc)
            # Some providers attach provenance to failures; retain it when given.
            for field in ("source", "source_url"):
                value = getattr(exc, field, None)
                if value is not None:
                    entry[field] = value
            continue

        entry["portfolio"] = portfolio
        for holding in portfolio["holdings"][:holdings_limit]:
            company = holding["company"]
            key = _normalise_name(company)
            if key not in companies:
                identity = None
                quote = None
                error = None
                try:
                    identity = stock_search.resolve(company)
                except StockSearchError as exc:
                    error = str(exc)
                except Exception as exc:
                    error = f"Stock search failed: {exc}"
                if identity is not None:
                    try:
                        quote = adapter.get_intraday(identity).to_dict()
                        if quote.get("status") in {"unavailable", "unlisted"} or quote.get("value") is None:
                            error = quote.get("note") or f"Quote {quote.get('status', 'unavailable')}."
                    except Exception as exc:
                        error = f"Price lookup failed: {exc}"
                companies[key] = (identity, quote, error)
            identity, quote, error = companies[key]
            entry["holdings"].append({
                "company": company,
                "weight_pct": holding["weight_pct"],
                "identity": identity,
                "quote": quote,
                "status": quote.get("status", "unavailable") if quote is not None else "unavailable",
                "error": error,
            })
    return {"ranking": ranking, "funds": funds}
