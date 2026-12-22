"""Market-data contract shared by all adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Quote:
    ticker: str
    metric: str
    value: float | None = None
    currency: str = "INR"
    unit: str = "INR"
    as_of: str = ""
    period: str = ""
    delay_minutes: int | None = None
    source: str = ""
    status: str = "ok"  # ok | delayed | unavailable | unlisted
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def usable(self) -> bool:
        return self.value is not None and self.status in {"ok", "delayed"}


class MarketDataAdapter(ABC):
    name = "base"

    @abstractmethod
    def get_intraday(self, company: dict) -> Quote:
        """Latest available price for the company."""

    @abstractmethod
    def get_yearly_performance(self, company: dict, year: int) -> Quote:
        """Calendar-year return in percent."""
