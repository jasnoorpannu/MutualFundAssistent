"""Deterministic parser for the fund-house holdings PDF.

The supplied PDF is a numbered list per page, not a complex table, so a
line-based parser is more reliable than generic table extraction.
"""

from __future__ import annotations

import re
import hashlib
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_NUMBERED = re.compile(r"^\s*(\d{1,2})\s*[.)]\s+(.+?)\s*$")
_BOILERPLATE_PREFIXES = (
    "source:",
    "page ",
    "indian mutual fund houses",
    "top 25 disclosed",
    "this document lists",
    "disclosures and are ordered",
)


@dataclass(frozen=True)
class PageHoldings:
    fund_house: str
    page: int
    holdings: tuple[tuple[int, str], ...]


def clean_company_name(raw: str) -> str:
    """Normalise whitespace and known PDF artefacts in a company name."""
    text = raw.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("L&T;", "L&T")
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text


def _is_boilerplate(line: str) -> bool:
    lowered = line.lower()
    return any(lowered.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES)

def extract_pdf_chunks(path: Path | str) -> tuple[str, int, list[dict]]:
    """Extract in-memory, page-scoped overlapping text chunks from a PDF."""
    path = Path(path)
    try:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF is encrypted and requires a password")
        chunks = []
        pages = 0
        for page_number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            pages += 1
            for start in range(0, len(text), 1300):
                part = text[start:start + 1500]
                if part:
                    chunks.append({"text": part, "filename": path.name, "source_page": page_number,
                                   "document_id": digest})
                if start + 1500 >= len(text):
                    break
        if not chunks:
            raise ValueError("PDF contains no extractable text; OCR is not supported")
        return digest, pages, chunks
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{path}': {exc}; OCR is not supported") from exc


def parse_holdings_pdf(path: Path | str) -> list[PageHoldings]:
    reader = PdfReader(str(path))
    pages: list[PageHoldings] = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        numbered: list[tuple[int, str]] = []
        for line in lines:
            match = _NUMBERED.match(line)
            if match:
                rank = int(match.group(1))
                name = clean_company_name(match.group(2))
                numbered.append((rank, name))

        if not numbered:
            continue

        first_rank_line = next(
            line for line in lines if _NUMBERED.match(line)
        )
        first_idx = lines.index(first_rank_line)
        fund_house = ""
        for line in reversed(lines[:first_idx]):
            if not _is_boilerplate(line):
                fund_house = clean_company_name(line)
                break
        if not fund_house:
            raise ValueError(f"Could not find fund-house heading on page {page_no}")

        pages.append(
            PageHoldings(
                fund_house=fund_house,
                page=page_no,
                holdings=tuple(numbered),
            )
        )

    return pages


def parse_holdings_rows(path: Path | str) -> list[dict]:
    rows: list[dict] = []
    for page in parse_holdings_pdf(path):
        for rank, company in page.holdings:
            rows.append(
                {
                    "fund_house": page.fund_house,
                    "rank": rank,
                    "company": company,
                    "source_page": page.page,
                }
            )
    return rows
