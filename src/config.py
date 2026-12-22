"""Shared configuration. All settings are free/local by default."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed
    def load_dotenv(*_args, **_kwargs):
        return False

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    chroma_dir: Path = ROOT / os.getenv("CHROMA_DIR", ".chroma")
    cache_dir: Path = ROOT / os.getenv("CACHE_DIR", ".cache")
    source_pdf_name: str = "CLE_ Tasks- Sachin Rawat.pdf"
    holdings_path: Path = ROOT / "data" / "holdings.json"
    companies_path: Path = ROOT / "data" / "companies.json"
    eval_path: Path = ROOT / "data" / "eval_queries.jsonl"
    fund_houses: tuple[str, ...] | None = None
    market_adapter: str = os.getenv("MARKET_ADAPTER", "yfinance")
    llm_provider: str = os.getenv("LLM_PROVIDER", "template")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    top_k: int = int(os.getenv("TOP_K", "5"))

    @property
    def source_pdf(self) -> Path:
        return self.data_dir / self.source_pdf_name

    @property
    def enabled_fund_houses(self) -> set[str] | None:
        raw = os.getenv("FUND_HOUSES", "all").strip().lower()
        if raw in {"all", "*", ""}:
            return None
        return {item.lower() for item in _csv(raw)}


settings = Settings()
