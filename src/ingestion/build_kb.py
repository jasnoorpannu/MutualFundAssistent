"""Build the structured knowledge base from the supplied PDF."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .company_catalog import CATALOG
from .pdf_parser import parse_holdings_rows

EXPECTED_HOUSES = 11
EXPECTED_PER_HOUSE = 25


def validate(rows: list[dict]) -> None:
    houses: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        houses[row["fund_house"]].append(row)

    if len(houses) != EXPECTED_HOUSES:
        raise ValueError(f"Expected {EXPECTED_HOUSES} fund houses, got {len(houses)}")

    for house, house_rows in houses.items():
        if len(house_rows) != EXPECTED_PER_HOUSE:
            raise ValueError(f"{house}: expected {EXPECTED_PER_HOUSE} holdings, got {len(house_rows)}")
        ranks = sorted(row["rank"] for row in house_rows)
        if ranks != list(range(1, EXPECTED_PER_HOUSE + 1)):
            raise ValueError(f"{house}: ranks are not 1..{EXPECTED_PER_HOUSE}: {ranks}")
        names = [row["company"] for row in house_rows]
        if len(set(names)) != len(names):
            raise ValueError(f"{house}: duplicate company names in holdings list")


def build_companies(rows: list[dict]) -> list[dict]:
    by_name: dict[str, dict] = {}
    for row in rows:
        name = row["company"]
        if name not in CATALOG:
            raise ValueError(f"No catalogue entry for source company: {name!r}")
        if name not in by_name:
            spec = CATALOG[name]
            by_name[name] = {
                "source_name": name,
                "canonical": spec["canonical"],
                "aliases": spec["aliases"],
                "tickers": spec["tickers"],
                "listing_status": spec["listing_status"],
                "note": spec["note"],
                "fund_houses": [],
                "source_pages": [],
            }
        record = by_name[name]
        if row["fund_house"] not in record["fund_houses"]:
            record["fund_houses"].append(row["fund_house"])
        if row["source_page"] not in record["source_pages"]:
            record["source_pages"].append(row["source_page"])

    return sorted(by_name.values(), key=lambda item: item["source_name"].lower())


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build(source_pdf: Path, holdings_path: Path, companies_path: Path) -> tuple[list[dict], list[dict]]:
    rows = parse_holdings_rows(source_pdf)
    validate(rows)
    companies = build_companies(rows)
    write_json(holdings_path, rows)
    write_json(companies_path, companies)
    return rows, companies


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from config import settings

    holdings, companies = build(settings.source_pdf, settings.holdings_path, settings.companies_path)
    print(f"Wrote {len(holdings)} holdings across {len({r['fund_house'] for r in holdings})} fund houses")
    print(f"Wrote {len(companies)} unique companies")
