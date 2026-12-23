"""Orchestrates retrieval, market data and grounded answer generation."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from difflib import get_close_matches

import numpy as np

from ..config import settings
from ..ingestion.pdf_parser import extract_pdf_chunks
from ..market.base import MarketDataAdapter, Quote
from ..market.fund_holdings import FundHoldingsError, FundHoldingsProvider
from ..market.fund_nav import FundNAVCategoryError, FundNAVError, FundNAVProvider
from ..market.stock_search import StockSearch, StockSearchAmbiguous, StockSearchError
from ..market.factory import get_adapter
from ..rag.embeddings import Embeddings
from ..rag.knowledge_base import build_index, load_json
from ..rag.vector_store import SearchResult, VectorStore
from ..understanding.ai_interpreter import InvalidInterpretation, interpret_query
from ..understanding.entity_resolver import get_resolver, normalize
from ..understanding.query_parser import ParsedQuery, _research_category, _research_period, parse_query
from .base_context import ContextBundle
from .fund_research import research as research_funds
from .llm import LLMUnavailable, get_llm
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .rendering import (
    _common_companies,
    _format_quote,
    _fund_house_rank_block,
    _fund_rank_text,
    _fund_research_text,
    _make_citations,
    render_template,
)


def _calendar_rank_request(query: str) -> ParsedQuery | None:
    """A complete category/year ranking starts a task; it never fills a holdings slot."""
    text = normalize(query)
    match = re.fullmatch(
        r'(?:(?:which|what) are |(?:show|give|tell) me |list )?(?:the )?(?:top|best) ([1-9]\d?) '
        r'((?:large|mid|small|flexi|multi)\s*cap|elss) (?:direct (?:plan )?growth )?'
        r'(?:mutual )?funds (?:in|for) ((?:19|20)\d{2})'
        r'(?: (?:according to|by|based on) (?:historical )?(?:nav(?: returns?)?|returns?))?', text)
    if match and (period := _research_period(match[3])):
        return ParsedQuery(raw=query, intent='fund_rank', fund_category=_research_category(match[2]),
                           period=period, limit=int(match[1]), trace=['intent=fund_rank', 'period=calendar'])
    return None


def _scheme_holdings_request(query: str, houses: dict[str, str]) -> ParsedQuery | None:
    """Route explicit top-N portfolio requests before the model can collapse a scheme to its AMC."""
    request = " ".join(query.split())
    # The sort clause can qualify the top-N list on either side of the scheme.
    # Remove it before extracting the scheme so it cannot become part of the name.
    criterion = re.search(
        r"\b(?:according to|by|based on)\s+(?:(?P<price>(?:(?:stock|share)\s+)?prices?)"
        r"|(?:portfolio\s+)?(?:holdings?|weights?))\b", request, re.I,
    )
    if criterion:
        request = (request[:criterion.start()].rstrip() + " " + request[criterion.end():].lstrip()).strip()
    match = re.fullmatch(
        r"(?:please\s+)?(?:(?:tell me|show me|give me|list|what (?:are|is))\s+)?(?:the\s+)?"
        r"(?P<prices>(?:(?:latest|current)\s+)?(?:(?:stock|share)\s+)?(?:prices?|quotes?)\s+(?:of|for)\s+(?:the\s+)?)?"
        r"top\s+(?P<count>[1-9]\d?)\s+(?:companies|stocks|equities|holdings)"
        r"\s+(?:in|of|for|held by)\s+(?:the\s+)?(?P<scheme>[\w&()'-]+(?:\s+[\w&().'-]+)*)\s*[.?!]?",
        request, re.IGNORECASE,
    )
    if match is None:
        return None
    intent = "portfolio_prices" if match["prices"] else "fund_holdings"
    if criterion and criterion["price"]:
        intent = "portfolio_price_rank"
    name = match['scheme'].rstrip('.?!')
    house = houses.get(normalize(name))
    if house and intent == 'fund_holdings':
        return ParsedQuery(raw=query, intent='holdings_list', fund_house=house, limit=int(match['count']),
                           needs_clarification=True, trace=['scope=ambiguous'],
                           clarification=f'Do you mean {house} overall, or a specific {house} scheme? Enter “overall” or its full scheme name.')
    if not name.casefold().endswith(' fund'):
        return None
    return ParsedQuery(raw=query, intent=intent, fund_name=name, limit=int(match["count"]),
                       trace=[f"intent={intent}", "scheme=explicit"])


def _numeric_tokens(text: str) -> set[str]:
    """Normalise numeric tokens so 100.0 and 100.00 compare equal."""
    return {f"{float(token):.2f}" for token in re.findall(r"\d+(?:\.\d+)?", text)}


def _without_citations(text: str) -> str:
    """Drop PDF-page citations; they are rendered in SOURCES, not answer prose."""
    text = re.sub(r"\[PDF page[^\]]*\]", "", text)
    text = re.sub(r"PDF page\s*\d+(?:\s*,\s*\d+)*", "", text)
    return text


@dataclass(frozen=True)
class HoldingRow:
    company: str
    weight_pct: float
    quote: Quote | None = None


@dataclass(frozen=True)
class PortfolioView:
    scheme: str
    as_of: str
    citation: str
    rows: tuple[HoldingRow, ...]
    field: str

    @classmethod
    def from_disclosure(cls, data, rows, field):
        return cls(data["fund_name"], data["as_of"], f"{data['source']}: {data['source_url']}",
                   tuple(rows), field)


@dataclass
class Answer:
    text: str
    parsed: ParsedQuery
    citations: list[str] = field(default_factory=list)
    quotes: list[Quote] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    mode: str = "template"
    context: ContextBundle | None = None
    portfolio: PortfolioView | None = None


class Answerer:
    def __init__(
        self,
        store: VectorStore | None = None,
        adapter: MarketDataAdapter | None = None,
        llm=None,
        holdings_path: Path | None = None,
        interpreter=None,
        fund_provider=None,
        fund_holdings_provider=None,
        stock_search=None,
    ):
        self._store = store
        self.adapter = adapter or get_adapter()
        self.llm = None if llm is False else (llm if llm is not None else get_llm())
        self.interpreter = interpreter
        self.fund_provider = fund_provider or FundNAVProvider()
        self.fund_holdings_provider = fund_holdings_provider or FundHoldingsProvider()
        self.stock_search = stock_search or StockSearch()
        self._pending_category_choices: list[str] = []
        self._pending_fund_rank: ParsedQuery | None = None
        self._pending_scope: ParsedQuery | None = None
        self._pending_dialogue: list[dict[str, str]] = []
        self._conversation: list[dict] = []
        # One slot per answered question, including clarifications and non-portfolio turns.
        self._portfolio_turns: list[PortfolioView | None] = []
        self._pending_field: str | None = None
        self.holdings_path = holdings_path or settings.holdings_path
        self.resolver = get_resolver()
        self.holdings = load_json(self.holdings_path)
        self._uploads: list[dict] = []
        self._upload_vectors = []
        self._upload_ids: set[str] = set()
        self._upload_embeddings = store.embeddings if store is not None else Embeddings(settings.embedding_model)

    def attach_pdf(self, path: str | Path) -> str:
        digest, pages, chunks = extract_pdf_chunks(path)
        if digest in self._upload_ids:
            return f"Already attached: {Path(path).name} (identical content)."
        try:
            vectors = self._upload_embeddings.embed([chunk["text"] for chunk in chunks])
        except Exception as exc:
            raise ValueError(f"Could not index PDF '{path}': {exc}") from exc
        self._uploads.extend(chunks)
        self._upload_vectors.extend(vectors)
        self._upload_ids.add(digest)
        return f"Attached {Path(path).name}: indexed {pages} pages and {len(chunks)} chunks."

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore(settings.chroma_dir, self._upload_embeddings)
            if not self._store.count() and not self._uploads:
                self._store = build_index()
        return self._store

    def _retrieve(self, parsed: ParsedQuery) -> list[dict]:
        where: dict[str, str] | None = None
        if parsed.fund_house and parsed.intent in {"holdings_list", "rank"}:
            where = {"fund_house": parsed.fund_house}
        elif len(parsed.companies) == 1 and parsed.intent in {
            "price", "yearly_performance", "membership", "rank", "compare"
        }:
            where = {"company": parsed.companies[0]}

        results: list[SearchResult] = (
            [] if parsed.intent == "unknown" and not parsed.companies and self._uploads
            else self.store.query(parsed.raw, top_k=settings.top_k, where=where)
        )
        for result in results:
            meta = result.document.metadata
            boost = 0.0
            if parsed.fund_house and meta.get("fund_house") == parsed.fund_house:
                boost += 0.12
            if parsed.companies and meta.get("company") in parsed.companies:
                boost += 0.10
            if meta.get("chunk_type") == "holding" and parsed.companies:
                boost += 0.02
            result.score += boost

        results.sort(key=lambda item: -item.score)
        contexts = [
            {
                "text": result.document.text,
                "metadata": result.document.metadata,
                "score": round(result.score, 4),
                "source_page": result.document.metadata.get("source_page", ""),
            }
            for result in results
        ]
        if self._uploads:
            query_vector = self._upload_embeddings.embed_one(parsed.raw)
            query_norm = np.linalg.norm(query_vector)
            scores = []
            for chunk, vector in zip(self._uploads, self._upload_vectors):
                denominator = query_norm * np.linalg.norm(vector)
                scores.append((float(np.dot(vector, query_vector) / denominator) if denominator else 0.0, chunk))
            scores.sort(key=lambda item: -item[0])
            for score, chunk in scores[:settings.top_k]:
                contexts.append({"text": chunk["text"], "metadata": {
                    "filename": chunk["filename"], "document_id": chunk["document_id"],
                    "source_page": chunk["source_page"], "chunk_type": "upload",
                }, "score": round(score, 4), "source_page": chunk["source_page"]})
        if parsed.intent == "unknown" and not parsed.companies and self._uploads:
            contexts = [c for c in contexts if c["metadata"].get("chunk_type") == "upload"]
        return contexts

    def _fetch_quotes(self, parsed: ParsedQuery) -> list[Quote]:
        targets = parsed.companies or ([parsed.company] if parsed.company else [])
        if parsed.intent not in {"price", "yearly_performance", "compare"} or not targets:
            return []

        yearly = parsed.intent == "yearly_performance" or (
            parsed.intent == "compare" and parsed.period is not None
        )
        quotes: list[Quote] = []
        for name in targets:
            record = self.resolver.company_record(name)
            if yearly:
                quotes.append(self.adapter.get_yearly_performance(record, parsed.period or 2025))
            else:
                quotes.append(self.adapter.get_intraday(record))
        return quotes

    def _grounded(self, text: str, bundle: ContextBundle, parsed: ParsedQuery) -> bool:
        context_text = " ".join(item["text"] for item in bundle.contexts)
        context_text += " " + " ".join(json.dumps(q.to_dict()) for q in bundle.quotes)
        context_text += " " + bundle.facts + " " + parsed.raw
        return _numeric_tokens(text) <= _numeric_tokens(context_text)

    def _expected_entities(self, parsed: ParsedQuery) -> list[str]:
        """ Companies whose omission from an LLM answer would change the facts. """
        if parsed.intent == "holdings_list" and parsed.fund_house:
            rows = sorted(
                [r for r in self.holdings if r["fund_house"] == parsed.fund_house],
                key=lambda r: r["rank"],
            )
            if parsed.limit:
                rows = rows[: parsed.limit]
            return [r["company"] for r in rows]
        if parsed.intent == "rank":
            return parsed.companies
        if parsed.intent == "common_holdings":
            return _common_companies(parsed, self.holdings)[1]
        return []

    def _preserves_facts(self, text: str, facts: str, parsed: ParsedQuery) -> bool:
        if not _numeric_tokens(_without_citations(facts)) <= _numeric_tokens(_without_citations(text)):
            return False
        lowered = text.lower()
        for company in self._expected_entities(parsed):
            if company.lower() not in lowered:
                return False
        return True

    def _verified_against_holdings(self, text: str, parsed: ParsedQuery) -> bool:
        """Reject LLM answers that invent a house/rank claim not in the data."""
        if not parsed.companies or parsed.intent == "membership":
            return True
        lowered = text.lower()
        if parsed.intent == "unknown":
            for company in parsed.companies:
                for house in self.resolver.company_record(company)["fund_houses"]:
                    if house.lower() not in lowered:
                        return False
        house_names = sorted(
            {row["fund_house"] for row in self.holdings}, key=len, reverse=True
        )
        mentioned = [house for house in house_names if house.lower() in lowered]
        for company in parsed.companies:
            held = set(self.resolver.company_record(company)["fund_houses"])
            for house in mentioned:
                if house.lower() in company.lower():  # e.g. "HDFC" inside "HDFC Bank"
                    continue
                if house not in held:
                    return False
        if "rank" in lowered:
            valid_ranks = {
                row["rank"] for row in self.holdings if row["company"] in parsed.companies
            }
            for match in re.finditer(r"rank\s+(\d+)", lowered):
                if int(match.group(1)) not in valid_ranks:
                    return False
        return True

    def _portfolio_followup(self, query: str) -> Answer | None:
        view = self._portfolio_turns[-1] if self._portfolio_turns else None
        offset = re.search(r"\b(\d{1,3}|one|two|three|four|five|six)\s+(?:questions?|turns?|messages?)\s+ago\b", query, re.I)
        if offset:
            value = offset[1].lower()
            back = int(value) if value.isdigit() else "one two three four five six".split().index(value) + 1
            view = self._portfolio_turns[-back] if 0 < back <= len(self._portfolio_turns) else None
        reference = offset or re.search(r"\b(these|those|their|them|above|listed)\b", query, re.I)
        weights = (re.search(r"\b(weights?|allocations?)\b", query, re.I)
                   or (re.search(r"\b(holdings?|portfolio|fund|assets?)\b", query, re.I)
                       and re.search(r"\b(percentages?|percent)\b|%", query, re.I)))
        prices = re.search(r"\b(prices?|quotes?)\b", query, re.I)
        if reference and (weights or offset):
            field = "weight" if weights else "price" if prices else self._pending_field or (
                self._portfolio_turns[-1].field if self._portfolio_turns and self._portfolio_turns[-1] else None)
            if not view or not field:
                self._pending_field = field
                msg = ("I don't have a portfolio list for that turn. Which earlier list should I use?"
                       if not view else "Would you like the portfolio weights or stock prices for that list?")
                return Answer(msg, ParsedQuery(raw=query, intent="unknown", needs_clarification=True,
                                               clarification=msg))
            if field == "weight":
                return self._portfolio_weights(query, view)
            return self._portfolio_prices(query, view.scheme, [row.company for row in view.rows], view)
        if view is None:
            return None
        scheme, companies = view.scheme, [row.company for row in view.rows]
        request = " ".join(query.casefold().strip(" ?.!").split())
        request = re.sub(r"^(?:please )?(?:tell me |show me |give me |what are )?", "", request)
        # Match intent and group reference independently of filler-word order.
        # Only tolerate misspellings of group nouns, never fuzzy-match company identities.
        words = re.findall(r"\w+", request)
        group_nouns = ("companies", "stocks", "holdings", "shares")
        fillers = set("what is are the of for in all above please latest current stock share price prices quote quotes their them these those".split())
        counts = [int(w) for w in words if w.isdecimal() and len(w) <= 2]
        by_reference = (bool(set(words) & {"price", "prices", "quote", "quotes"})
                        and bool(set(words) & {"these", "those", "them", "their", "above"})
                        and all(w in fillers or (w.isdecimal() and len(w) <= 2)
                                or get_close_matches(w, group_nouns, n=1, cutoff=0.84) for w in words))
        named = re.fullmatch(
            rf"(?:the )?top (\d+) (?:companies|stocks|holdings) (?:in|of) (?:the )?{re.escape(scheme.casefold())}",
            request,
        )
        if named and view.field == "price" and 0 < int(named[1]) <= len(companies):
            companies = companies[:int(named[1])]
        elif not by_reference:
            return None
        elif counts and counts != [len(companies)]:
            return Answer(text=f"The previous list contains {len(companies)} holdings. Which ones should I price?",
                          parsed=ParsedQuery(raw=query, intent="price", needs_clarification=True))
        return self._portfolio_prices(query, scheme, companies, view)

    def _portfolio_weights(self, query, view):
        lines = [f"Portfolio weights in {view.scheme} as of {view.as_of} (same order as the selected list):"]
        lines.extend(f"{i}. {row.company} — {row.weight_pct:.2f}% of the fund."
                     for i, row in enumerate(view.rows, 1))
        text = "\n".join(lines)
        parsed = ParsedQuery(raw=query, intent="portfolio_weights", fund_name=view.scheme,
                             companies=[row.company for row in view.rows])
        return Answer(text, parsed, citations=[view.citation], context=ContextBundle([], [], facts=text),
                      portfolio=replace(view, field="weight"), trace=["context=stored_portfolio", "field=weight_pct"])

    def _portfolio_price_rank(self, parsed, data):
        priced, missing = [], []
        for holding in data["holdings"]:
            company = holding["company"]
            try:
                record = self.stock_search.resolve(company)
            except StockSearchError as exc:
                missing.append(f"{company}: {exc}")
                continue
            quote = self.adapter.get_intraday(record)
            if quote.usable and quote.currency == "INR" and math.isfinite(quote.value) and quote.value > 0:
                priced.append(HoldingRow(company, holding["weight_pct"], quote))
            else:
                missing.append(f"{company}: no comparable INR quote")
        priced.sort(key=lambda row: -row.quote.value)
        leaders = priced[:parsed.limit or 1]
        quotes = [row.quote for row in leaders]
        scheme = data["fund_name"]
        lines = [f"{scheme}: highest latest available INR prices per share among verified quotes "
                 f"(portfolio disclosed {data['as_of']}).",
                 f"Coverage: {len(priced)} priced / {len(data['holdings'])} displayed holdings; "
                 f"total reported: {data.get('total_holdings') or 'unknown'}."]
        lines.extend(f"{i}. {row.company} ({row.quote.ticker}) — {_format_quote(row.quote)}"
                     for i, row in enumerate(leaders, 1))
        if missing:
            lines.append("Excluded from ranking: " + "; ".join(missing))
        view = PortfolioView.from_disclosure(data, leaders, "price") if leaders else None
        text = "\n".join(lines)
        return Answer(text=text, parsed=parsed, quotes=quotes,
                      citations=[f"{data['source']}: {data['source_url']}", *_make_citations([], quotes)],
                      context=ContextBundle([], quotes, facts=text, fund_data=data), portfolio=view,
                      trace=[*parsed.trace, "fund_holdings=available", "rank=price_per_share"])

    def _portfolio_prices(self, query: str, scheme: str, companies: list[str], view: PortfolioView) -> Answer:
        parsed = ParsedQuery(raw=query, intent="price", companies=list(companies), fund_name=scheme)
        lines = [f"Latest available stock prices for the reported holdings of {scheme}:"]
        quotes = []
        rows = {row.company: row for row in view.rows}
        displayed = []
        for company in companies:
            try:
                record = self.stock_search.resolve(company)
            except StockSearchError as exc:
                lines.append(f"{company} — price unavailable: {exc}")
                displayed.append(replace(rows[company], quote=None))
                continue
            quote = self.adapter.get_intraday(record)
            quotes.append(quote)
            lines.append(f"{company} ({quote.ticker or 'no ticker'}) — {_format_quote(quote)}")
            displayed.append(replace(rows[company], quote=quote))
        text = "\n".join(lines)
        result_view = replace(view, rows=tuple(displayed), field="price")
        return Answer(text=text, parsed=parsed, quotes=quotes, citations=_make_citations([], quotes),
                      context=ContextBundle([], quotes, facts=text),
                      trace=["context=previous_portfolio", "generation=template"], portfolio=result_view)

    def answer(self, query: str) -> Answer:
        answer = self._answer_turn(query)
        self._portfolio_turns.append(answer.portfolio)
        del self._portfolio_turns[:-6]
        if not answer.parsed.needs_clarification:
            self._pending_field = None
            if answer.portfolio:
                self._pending_dialogue.clear()
                self._pending_category_choices = []
                self._pending_fund_rank = None
        if self.interpreter is not None:
            parsed = answer.parsed
            companies = parsed.companies
            if answer.portfolio:
                companies = [row.company for row in answer.portfolio.rows]
            elif parsed.intent == "holdings_list" and parsed.fund_house and answer.context:
                companies = self._expected_entities(parsed)
            self._conversation.append({
                "question": query[:600], "answer": answer.text[:1200],
                "fund_name": parsed.fund_name, "fund_house": parsed.fund_house,
                "companies": list(companies[:50]) if not parsed.needs_clarification else [],
            })
            del self._conversation[:-6]
        return answer

    def _answer_turn(self, query: str) -> Answer:
        followup = self._portfolio_followup(query)
        if followup is not None:
            return followup
        explicit = _calendar_rank_request(query) or _scheme_holdings_request(query, self.resolver.house_alias_to_name)
        scope = self._pending_scope
        reply = normalize(query)
        if explicit is None and scope:
            if reply in {'overall', 'fund house', 'the fund house', normalize(scope.fund_house) + ' overall'}:
                explicit = replace(scope, raw=query, needs_clarification=False, clarification=None,
                                   houses=[scope.fund_house], trace=['scope=house'])
            elif (reply.endswith(' fund') and any(reply.startswith(alias + ' ') for alias, house in
                    self.resolver.house_alias_to_name.items() if house == scope.fund_house)):
                explicit = ParsedQuery(raw=query, intent='fund_holdings', fund_name=query.strip().rstrip('.?!'),
                                       limit=scope.limit, trace=['scope=scheme'])
        # A fresh question supplies its own subject; a short slot reply or an
        # explicit reference ("those funds", "the previous list") keeps context.
        standalone = (_research_category(query) and _research_period(query)
                      and re.search(r'\bfunds\b', reply) and re.search(r'\b(?:rank|best|top|highest)\b', reply)
                      and not re.search(r'\b(?:their|those|these|them|that|above|previous|earlier|listed|same)\b', reply))
        if explicit is not None or standalone:
            self._pending_dialogue.clear()
            self._pending_fund_rank = None
            self._pending_category_choices.clear()
            self._pending_field = None
        self._pending_scope = explicit if explicit and explicit.needs_clarification else None
        view = self._portfolio_turns[-1] if self._portfolio_turns else None
        if not explicit and view and query.strip().casefold() == view.scheme.casefold():
            explicit = ParsedQuery(raw=query, intent="fund_holdings", fund_name=view.scheme,
                                         limit=len(view.rows), trace=["scheme=repeated"])
        chosen = next((choice for choice in self._pending_category_choices
                       if choice.casefold() == query.strip().casefold()), None)
        if (not chosen and self._pending_fund_rank and not self._pending_category_choices
                and "?" not in query and 1 <= len(query.split()) <= 8):
            chosen = query.strip()
        if explicit is not None:
            parsed = explicit
            trace = list(parsed.trace)
        elif chosen and self._pending_fund_rank:
            parsed = replace(self._pending_fund_rank, raw=self._pending_fund_rank.raw + "\n" + query,
                             fund_category=chosen, needs_clarification=False, clarification=None)
            trace = list(parsed.trace) + ["category=selected"]
        elif self.interpreter is None:
            parsed = parse_query(query)
            trace = list(parsed.trace)
        else:
            try:
                parsed = interpret_query(self.interpreter, query, self._pending_dialogue, bool(self._uploads),
                                         conversation=[] if standalone else self._conversation)
                trace = list(parsed.trace) + ["interpretation=ai"]
                prior = self._portfolio_turns[parsed.reference_turn - 1] if parsed.reference_turn else None
                if parsed.intent == "price" and prior:
                    result = self._portfolio_prices(query, prior.scheme, parsed.companies, prior)
                    result.trace = trace + ["generation=template"]
                    self._pending_dialogue.clear()
                    return result
            except InvalidInterpretation as exc:
                parsed = ParsedQuery(raw=query, intent="unknown", needs_clarification=True,
                                     clarification="I couldn't interpret that question reliably. Please rephrase it.")
                return Answer(text=parsed.clarification, parsed=parsed,
                              trace=[f"interpretation_invalid={exc}"])
            except LLMUnavailable as exc:
                parsed = ParsedQuery(raw=query, intent="unknown", needs_clarification=True,
                                     clarification="AI question interpretation is unavailable. Check the configured Ollama model and try again.")
                return Answer(text=parsed.clarification, parsed=parsed,
                              trace=[f"interpretation_unavailable={exc}"])
        if (self.interpreter is not None and parsed.intent == "fund_house_rank"
                and not parsed.needs_clarification and not self._pending_dialogue
                and not re.search(r"\b(?:proxy|fund[\s-]+houses?|amc)\b", query, re.IGNORECASE)):
            parsed.needs_clarification = True
            parsed.clarification = (
                "The holdings proxy does not show individual fund returns or support investment recommendations. "
                "Would you like a fund-house holdings-based historical stock-return proxy instead?"
            )
        if (self.interpreter is not None and parsed.intent == "fund_house_rank"
                and self._pending_dialogue
                and "proxy" in self._pending_dialogue[-1]["content"].lower()):
            reply = query.lower()
            negative = re.search(r"\b(?:no|not|don't|do not|without)\b", reply)
            accepted = re.search(r"\b(?:yes|yeah|yep|sure|okay|ok|proceed|proxy)\b", reply)
            if negative or not accepted:
                parsed.needs_clarification = True
                parsed.clarification = (
                    "Yearly fund returns are not in the data. Would you like the "
                    "fund-house holdings-based historical stock-return proxy instead?"
                )
        if parsed.intent == "fund_house_rank" and parsed.years_back == 0:
            parsed.needs_clarification = True
            parsed.clarification = "Please specify at least one completed calendar year."

        if self.interpreter is None and parsed.needs_clarification and parsed.intent == "unknown" and not parsed.companies and self._uploads:
            parsed.needs_clarification = False
            parsed.clarification = None
        if parsed.needs_clarification:
            if self.interpreter is not None:
                self._pending_dialogue.extend([
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": parsed.clarification or "Could you clarify?"},
                ])
                self._pending_dialogue = self._pending_dialogue[-12:]
            return Answer(
                text=parsed.clarification or "Could you clarify?",
                parsed=parsed,
                trace=trace + ["clarification"],
            )
        if parsed.external_companies and parsed.intent in {"price", "yearly_performance", "compare"}:
            records = []
            try:
                for name in parsed.companies:
                    records.append(self.stock_search.resolve(name) if name in parsed.external_companies
                                   else self.resolver.company_record(name))
            except StockSearchAmbiguous as exc:
                parsed.needs_clarification = True
                parsed.clarification = str(exc)
                if self.interpreter is not None:
                    self._pending_dialogue.extend([
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": parsed.clarification},
                    ])
                    self._pending_dialogue = self._pending_dialogue[-12:]
                return Answer(text=parsed.clarification, parsed=parsed, trace=trace + ["clarification"])
            except StockSearchError as exc:
                return Answer(text=f"Could not identify the stock: {exc}", parsed=parsed,
                              trace=trace + [f"stock_search_unavailable={exc}"])
            yearly = parsed.intent == "yearly_performance" or (parsed.intent == "compare" and parsed.period is not None)
            quotes = [self.adapter.get_yearly_performance(record, parsed.period or 2025) if yearly
                      else self.adapter.get_intraday(record) for record in records]
            label = "Calendar-year price return" if yearly else "Latest available price"
            text = "\n".join(f"{label}: {record['canonical']} ({quote.ticker or 'no ticker'}) — {_format_quote(quote)}"
                             for record, quote in zip(records, quotes))
            inputs = [{"company": record["canonical"], "identity": record, "quote": quote.to_dict()}
                      for record, quote in zip(records, quotes)]
            bundle = ContextBundle([], quotes, facts=text, market_inputs=inputs)
            self._pending_dialogue.clear()
            self._pending_category_choices = []
            self._pending_fund_rank = None
            return Answer(text=text, parsed=parsed, quotes=quotes, context=bundle,
                          citations=_make_citations([], quotes), trace=trace + ["generation=template", "stock_search=used"])
        if parsed.intent in {"fund_holdings", "portfolio_prices", "portfolio_price_rank"}:
            try:
                data = self.fund_holdings_provider.top(parsed.fund_name, parsed.limit or 1)
            except FundHoldingsError as exc:
                return Answer(text=f"Fund portfolio holdings unavailable: {exc}", parsed=parsed,
                              trace=trace + [f"fund_holdings_unavailable={exc}"])
            self._pending_dialogue.clear()
            self._pending_category_choices = []
            self._pending_fund_rank = None
            if parsed.intent == "portfolio_price_rank":
                return self._portfolio_price_rank(parsed, data)
            displayed = data["holdings"][:parsed.limit or 1]
            if displayed:
                view = PortfolioView.from_disclosure(data, (HoldingRow(item["company"], item["weight_pct"])
                                                            for item in displayed), "weight")
                if parsed.intent == "portfolio_prices":
                    answer = self._portfolio_prices(query, view.scheme, [row.company for row in view.rows], view)
                    answer.citations.insert(0, f"{data['source']}: {data['source_url']}")
                    answer.trace = trace + ["fund_holdings=available", "generation=template"]
                    return answer
            text = f"Largest reported stock holdings of {data['fund_name']} as of {data['as_of']}:\n"
            text += "\n".join(
                f"{index}. {item['company']} — {item['weight_pct']:.2f}% of the fund."
                for index, item in enumerate(displayed, 1)
            )
            if data.get("total_holdings") is not None and data["total_holdings"] > len(data["holdings"]):
                text += f"\nThe source displays {len(data['holdings'])} of {data['total_holdings']} reported holdings."
            bundle = ContextBundle([], [], facts=text, fund_data=data)
            return Answer(text=text, parsed=parsed,
                          citations=[f"{data['source']}: {data['source_url']}"], context=bundle,
                          trace=trace + ["generation=template", "fund_holdings=available"], portfolio=view)
        if parsed.intent in {"fund_rank", "fund_research"}:
            try:
                if parsed.period is None:
                    data = self.fund_provider.rank(parsed.fund_category, parsed.years_back or 1, parsed.limit or 1)
                else:
                    data = self.fund_provider.rank(parsed.fund_category, parsed.years_back or 1,
                                                   parsed.limit or 1, calendar_year=parsed.period)
            except FundNAVCategoryError as exc:
                parsed.needs_clarification = True
                parsed.clarification = f"{exc}. Which one category would you like to compare?"
                self._pending_category_choices = exc.choices
                self._pending_fund_rank = parsed
                if self.interpreter is not None:
                    self._pending_dialogue.extend([
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": parsed.clarification},
                    ])
                    self._pending_dialogue = self._pending_dialogue[-12:]
                return Answer(text=parsed.clarification, parsed=parsed, trace=trace + ["clarification"])
            except FundNAVError as exc:
                return Answer(text=f"Fund NAV comparison unavailable: {exc}", parsed=parsed,
                              trace=trace + [f"fund_nav_unavailable={exc}"])
            self._pending_dialogue.clear()
            self._pending_category_choices = []
            self._pending_fund_rank = None
            if parsed.intent == "fund_research":
                evidence = research_funds(data, self.fund_holdings_provider, self.stock_search,
                                          self.adapter, parsed.holdings_limit or 1)
                evidence["requested_holdings"] = parsed.holdings_limit or 1
                text = _fund_research_text(evidence)
                quotes = [Quote(**item["quote"]) for group in evidence["funds"] for item in group["holdings"]
                          if item.get("quote")]
                citations = [f"{data['source']}: {data['source_url']}"]
                citations.extend(dict.fromkeys(
                    f"{group['portfolio']['source']}: {group['portfolio']['source_url']}"
                    for group in evidence["funds"] if group.get("portfolio")
                ))
                citations.extend(dict.fromkeys(f"{quote.source} ({quote.period}, {quote.status})"
                                               for quote in quotes))
                bundle = ContextBundle([], quotes, facts=text, fund_data=evidence)
                return Answer(text=text, parsed=parsed, quotes=quotes, citations=citations, context=bundle,
                              trace=trace + ["generation=template", "fund_research=available"])
            text = _fund_rank_text(data)
            bundle = ContextBundle([], [], facts=text, fund_data=data)
            citations = [f"{data['source']}: {data['source_url']}"]
            return Answer(text=text, parsed=parsed, citations=citations, context=bundle,
                          trace=trace + ["generation=template", "fund_nav=available"])
        self._pending_dialogue.clear()
        self._pending_category_choices = []
        self._pending_fund_rank = None

        contexts = self._retrieve(parsed)
        trace.append(f"retrieved={len(contexts)} chunks")
        market_inputs = []
        ranking = ""
        if parsed.intent == "fund_house_rank":
            ranking, quotes, market_inputs = _fund_house_rank_block(parsed, self.holdings, self.adapter, self.resolver)
        else:
            quotes = self._fetch_quotes(parsed)
        trace.append(f"market_quotes={len(quotes)}")
        template_text = render_template(parsed, contexts, quotes, self.holdings, self.resolver, ranking=ranking)
        document_only = parsed.intent == "unknown" and not parsed.companies and bool(self._uploads)
        bundle = ContextBundle(contexts, quotes, facts="" if document_only else template_text, market_inputs=market_inputs)
        citations = _make_citations(contexts, quotes, market_inputs)

        if self.llm is not None:
            try:
                text = self.llm.answer(SYSTEM_PROMPT, build_user_prompt(parsed, bundle)).strip()
                if parsed.intent == "fund_house_rank" and text != template_text:
                    raise LLMUnavailable("LLM answer changed the calculated ranking or its caveats")
                if not self._grounded(text, bundle, parsed):
                    raise LLMUnavailable("LLM answer contained ungrounded numbers")
                if not self._verified_against_holdings(text, parsed):
                    raise LLMUnavailable("LLM answer invented a house or rank claim")
                if parsed.intent != "unknown" and not self._preserves_facts(
                    text, template_text, parsed
                ):
                    raise LLMUnavailable("LLM answer dropped or altered structured facts")
                trace.append("generation=llm")
                return Answer(
                    text=text, parsed=parsed, citations=citations, quotes=quotes,
                    sources=contexts, trace=trace, mode="llm", context=bundle,
                )
            except LLMUnavailable as exc:
                trace.append(f"llm_fallback={exc}")

        trace.append("generation=template")
        text = template_text
        return Answer(
            text=text, parsed=parsed, citations=citations, quotes=quotes,
            sources=contexts, trace=trace, mode="template", context=bundle,
        )


