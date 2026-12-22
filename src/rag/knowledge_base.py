"""Turn structured holdings into retrieval-ready documents."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import settings
from .embeddings import Embeddings
from .vector_store import Document, VectorStore


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_documents(holdings: list[dict]) -> list[Document]:
    documents: list[Document] = []
    by_house: dict[str, list[dict]] = {}

    for row in holdings:
        house = row["fund_house"]
        by_house.setdefault(house, []).append(row)
        documents.append(
            Document(
                id=f"holding::{house}::{row['rank']}::{row['company']}",
                text=(
                    f"Fund house: {house}. Disclosed top-25 equity holding rank {row['rank']}: "
                    f"{row['company']}. Source: AMC monthly portfolio disclosures, "
                    f"October 2026, page {row['source_page']}."
                ),
                metadata={
                    "chunk_type": "holding",
                    "fund_house": house,
                    "company": row["company"],
                    "rank": int(row["rank"]),
                    "source_page": int(row["source_page"]),
                },
            )
        )

    for house, rows in by_house.items():
        listing = ", ".join(f"{row['rank']}. {row['company']}" for row in rows)
        documents.append(
            Document(
                id=f"house::{house}",
                text=(
                    f"Fund house: {house}. Its top 25 disclosed equity holdings for October 2026 "
                    f"are: {listing}. Source: AMC monthly portfolio disclosures, page {rows[0]['source_page']}."
                ),
                metadata={
                    "chunk_type": "house_summary",
                    "fund_house": house,
                    "company": "",
                    "rank": 0,
                    "source_page": int(rows[0]["source_page"]),
                },
            )
        )

    return documents


def build_index(
    holdings_path: Path | None = None,
    persist_dir: Path | None = None,
    embedding_model: str | None = None,
) -> VectorStore:
    holdings = load_json(holdings_path or settings.holdings_path)
    enabled = settings.enabled_fund_houses
    if enabled:
        holdings = [row for row in holdings if row["fund_house"].lower() in enabled]
        if not holdings:
            raise ValueError(f"No holdings match FUND_HOUSES={sorted(enabled)}")

    embeddings = Embeddings(embedding_model or settings.embedding_model)
    store = VectorStore(persist_dir or settings.chroma_dir, embeddings)
    documents = build_documents(holdings)

    # Rebuild so config changes (fund-house subset) and source-doc changes take effect.
    store.reset()
    store.add(documents)
    return store


if __name__ == "__main__":
    store = build_index()
    print(f"Index ready: backend={store.mode}, documents={store.count()}")
