"""Context passed to the answer generator."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..market.base import Quote


@dataclass
class ContextBundle:
    contexts: list[dict]
    quotes: list[Quote]
    facts: str = ""
    market_inputs: list[dict] = field(default_factory=list)
    fund_data: dict | None = None
