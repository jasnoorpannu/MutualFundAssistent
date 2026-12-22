"""Check all curated ticker candidates against Yahoo Finance in one batch.

Usage: python -m scripts.validate_tickers
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import settings


def main() -> None:
    companies = json.loads(settings.companies_path.read_text(encoding="utf-8"))
    tickers = sorted({ticker for company in companies for ticker in company["tickers"]})
    print(f"Checking {len(tickers)} ticker candidates...")

    data = yf.download(
        " ".join(tickers),
        period="5d",
        interval="1d",
        threads=True,
        progress=False,
        auto_adjust=False,
    )
    closes = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data

    good = [ticker for ticker in tickers if ticker in closes and not closes[ticker].dropna().empty]
    bad = [ticker for ticker in tickers if ticker not in good]

    print(f"GOOD: {len(good)}")
    print(f"BAD:  {len(bad)}")
    if bad:
        print("\nFailing candidates:")
        for ticker in bad:
            print(f"  - {ticker}")


if __name__ == "__main__":
    main()
