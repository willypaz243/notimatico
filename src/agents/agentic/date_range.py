"""Publication-date window an agentic search is restricted to."""

import re
from dataclasses import dataclass
from datetime import date, timedelta

ISO_INTERVAL = re.compile(r"(\d{4}-\d{2}-\d{2})\s*:\s*(\d{4}-\d{2}-\d{2})")
YEAR_INTERVAL = re.compile(r"(\d{4})\s*[-:]\s*(\d{4})")
YEAR = re.compile(r"\d{4}")


@dataclass(frozen=True)
class DateRange:
    """Inclusive interval of publication dates allowed in a search.

    Attributes:
        start: Earliest publication date.
        end: Latest publication date.
    """

    start: date
    end: date

    @classmethod
    def from_text(cls, text: str) -> "DateRange | None":
        """Read a window written by the model, or None when unparseable.

        Args:
            text: A year, a pair of years, a pair of ISO dates, or a
                previously generated label.

        Returns:
            The parsed window, or None when no interval can be read.
        """
        value = text.strip()
        iso = ISO_INTERVAL.fullmatch(value)
        if iso:
            return cls(date.fromisoformat(iso[1]), date.fromisoformat(iso[2]))
        years = YEAR_INTERVAL.fullmatch(value)
        if years:
            return cls(date(int(years[1]), 1, 1), date(int(years[2]), 12, 31))
        if YEAR.fullmatch(value):
            year = int(value)
            return cls(date(year, 1, 1), date(year, 12, 31))
        return None

    @classmethod
    def recent(cls, today: date) -> "DateRange":
        """The twelve months ending on the given date.

        Args:
            today: Reference date, normally the current date.

        Returns:
            A window favoring the most recent news.
        """
        return cls(today - timedelta(days=365), today)

    @property
    def label(self) -> str:
        """The interval serialized back into a model-readable string."""
        return f"{self.start.isoformat()}:{self.end.isoformat()}"

    def widened(self) -> "DateRange":
        """Double the window towards older news, keeping its latest date.

        Returns:
            A window reaching twice as far back.
        """
        span = (self.end - self.start).days + 1
        return DateRange(self.start - timedelta(days=span), self.end)

    def widens(self, previous: "DateRange") -> bool:
        """Check that this window strictly extends a previous search window.

        Reformulations may choose a wider range but never one that drops
        dates already searched.

        Args:
            previous: The window used by the preceding search.

        Returns:
            True when this window starts earlier and ends no earlier than
            the previous one.
        """
        return self.start < previous.start and self.end >= previous.end
