"""Scheme-level holdings disclosed on public WealthGamma fund pages."""

from datetime import datetime
from html.parser import HTMLParser
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class FundHoldingsError(Exception):
    """The requested scheme or its disclosed holdings could not be verified."""


_BASE = "https://wealthgamma.com/mutual-funds/"
_SOURCE = "WealthGamma (fund-house monthly portfolio)"
_VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})


def _scheme_name(name):
    """Remove only plan/option qualifiers following the complete scheme name."""
    name = " ".join(name.split())
    match = re.fullmatch(r"(.+\bfunds?)\s*(.*)", name, re.IGNORECASE)
    if not match:
        raise FundHoldingsError("Provide the complete fund scheme name, including 'Fund'.")
    scheme, suffix = match.groups()
    suffix = suffix.strip(" -–—,()")
    if suffix:
        tokens = re.findall(r"[a-z]+", suffix.lower())
        if (not tokens or re.sub(r"[a-z\s\-–—,()/]", "", suffix.lower())
                or any(token not in {"direct", "regular", "plan", "growth", "option"} for token in tokens)):
            raise FundHoldingsError("The fund name has an unsupported or ambiguous plan/option suffix.")
    return scheme


def _identity(name):
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))


class _Node:
    def __init__(self, tag, attrs=()):
        self.tag = tag
        self.attrs = dict(attrs)
        self.children = []

    def text(self):
        return " ".join("".join(child.text() if isinstance(child, _Node) else child
                                for child in self.children).split())

    def descendants(self, tag):
        for child in self.children:
            if isinstance(child, _Node):
                if child.tag == tag:
                    yield child
                yield from child.descendants(tag)


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = _Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in _VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(_Node(tag, attrs))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        if self.stack[-1].tag not in {"script", "style"}:
            self.stack[-1].children.append(data)


class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if parsed.scheme != "https" or parsed.netloc.lower() != "wealthgamma.com":
            raise FundHoldingsError("WealthGamma redirected to an untrusted domain.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url):
    request = Request(url, headers={"User-Agent": "InvestmentAssistant/1.0 (public fund portfolio research)"})
    with build_opener(_SafeRedirect()).open(request, timeout=15) as response:
        data = response.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise FundHoldingsError("The fund page is too large to process safely.")
    return data.decode("utf-8")


class FundHoldingsProvider:
    def __init__(self, fetch=None):
        """Accept an optional callable taking a URL and returning HTML text or bytes."""
        self._fetch = fetch if fetch is not None else _fetch

    def top(self, fund_name: str, limit: int = 1) -> dict:
        """Return the source's displayed holdings for caller-side selection.

        Some pages show only the leading entries of a larger portfolio;
        ``limit`` is the requested display count, not a retrieval cutoff.
        """
        if not isinstance(fund_name, str) or not fund_name.strip():
            raise FundHoldingsError("A complete fund scheme name is required.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise FundHoldingsError("The requested holdings count must be a positive integer.")
        scheme = _scheme_name(fund_name)
        identity = _identity(scheme)
        if not identity or len(identity.split()) < 2 or not scheme.isascii():
            raise FundHoldingsError("The fund scheme name is incomplete or unsupported.")
        slug = "-".join(identity.split())
        url = f"{_BASE}{slug}/"
        try:
            html = self._fetch(url)
            if isinstance(html, bytes):
                html = html.decode("utf-8")
            if not isinstance(html, str):
                raise ValueError("fetch did not return HTML text")
        except FundHoldingsError:
            raise
        except (HTTPError, URLError, OSError, UnicodeError, ValueError) as exc:
            raise FundHoldingsError(f"Unable to retrieve holdings for '{scheme}' from WealthGamma: {exc}") from exc

        parser = _PageParser()
        try:
            parser.feed(html)
            parser.close()
        except (ValueError, RecursionError) as exc:
            raise FundHoldingsError("The fund page could not be parsed.") from exc
        headings = list(parser.root.descendants("h1"))
        if len(headings) != 1:
            raise FundHoldingsError("The fund page has no unambiguous scheme heading.")
        heading = headings[0].text()
        try:
            page_identity = _identity(_scheme_name(heading))
        except FundHoldingsError as exc:
            raise FundHoldingsError("The fund page has an invalid scheme heading.") from exc
        if page_identity != identity:
            raise FundHoldingsError(f"Fund identity mismatch: requested '{scheme}', page identifies '{heading}'.")

        sections = []
        for section in parser.root.descendants("section"):
            for h2 in section.descendants("h2"):
                text = h2.text()
                match = re.fullmatch(r"(.+?)\s+Portfolio\s+Holdings", text, re.IGNORECASE)
                if match and _identity(match.group(1)) == identity:
                    sections.append(section)
                    break
        if len(sections) != 1:
            raise FundHoldingsError(f"No unambiguous portfolio holdings section is available for '{scheme}'.")
        section = sections[0]
        dates = []
        counts = []
        for paragraph in section.descendants("p"):
            text = paragraph.text()
            match = re.search(r"\bAs\s+on\s+(\d{2}-\d{2}-\d{4})\b", text, re.IGNORECASE)
            if match:
                dates.append(match.group(1))
                count = re.search(r"\b(\d+)\s+holdings\b", text, re.IGNORECASE)
                if count:
                    counts.append(int(count.group(1)))
        if len(dates) != 1:
            raise FundHoldingsError("The portfolio disclosure date is missing or ambiguous.")
        try:
            datetime.strptime(dates[0], "%d-%m-%Y")
        except ValueError as exc:
            raise FundHoldingsError("The portfolio disclosure date is invalid.") from exc

        candidates = []
        for table in section.descendants("table"):
            heads = list(table.descendants("thead"))
            if len(heads) != 1:
                continue
            rows = list(heads[0].descendants("tr"))
            if len(rows) != 1:
                continue
            headers = [cell.text().lower().replace(" ", "") for cell in rows[0].children
                       if isinstance(cell, _Node) and cell.tag in {"th", "td"}]
            if headers.count("holdings") == 1 and headers.count("weight%") == 1:
                candidates.append((table, headers.index("holdings"), headers.index("weight%"), len(headers)))
        if len(candidates) != 1:
            raise FundHoldingsError("The portfolio holdings table is missing or ambiguous.")
        table, company_index, weight_index, column_count = candidates[0]
        bodies = list(table.descendants("tbody"))
        if len(bodies) != 1:
            raise FundHoldingsError("The portfolio holdings table has no unambiguous body.")
        holdings = []
        seen = set()
        for row in bodies[0].descendants("tr"):
            cells = [cell for cell in row.children if isinstance(cell, _Node) and cell.tag in {"th", "td"}]
            if len(cells) != column_count:
                raise FundHoldingsError("The portfolio table contains an incomplete holding.")
            company = cells[company_index].text()
            weight_text = cells[weight_index].text()
            if not company or not re.fullmatch(r"\d+(?:\.\d+)?%", weight_text):
                raise FundHoldingsError("The portfolio table contains an invalid security name or weight.")
            weight = float(weight_text[:-1])
            key = company.casefold()
            if not 0 <= weight <= 100 or key in seen:
                raise FundHoldingsError("The portfolio table contains an invalid or duplicate holding.")
            seen.add(key)
            holdings.append({"company": company, "weight_pct": weight})
        if not holdings:
            raise FundHoldingsError(f"No disclosed portfolio holdings are available for '{scheme}'.")
        if len(counts) > 1 or (counts and counts[0] < len(holdings)):
            raise FundHoldingsError("The disclosed holdings count is inconsistent with the portfolio table.")
        if any(a["weight_pct"] < b["weight_pct"] for a, b in zip(holdings, holdings[1:])):
            raise FundHoldingsError("The source portfolio table is not ordered by weight.")
        return {"fund_name": heading, "as_of": dates[0], "holdings": holdings,
                "total_holdings": counts[0] if counts else None,
                "source": _SOURCE, "source_url": url}
