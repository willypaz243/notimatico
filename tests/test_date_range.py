"""Tests of the agent's publication-date search window."""

from datetime import date

from src.agents.agentic.date_range import DateRange


def test_date_range_parses_a_single_year():
    """A single year becomes the full inclusive interval of that year."""
    window = DateRange.from_text("2026")

    assert window == DateRange(date(2026, 1, 1), date(2026, 12, 31))


def test_date_range_parses_an_explicit_interval():
    """Two years or two ISO dates delimit an arbitrary interval."""
    assert DateRange.from_text("2024:2026") == DateRange(date(2024, 1, 1), date(2026, 12, 31))
    assert DateRange.from_text("2026-01-01:2026-09-30") == DateRange(
        date(2026, 1, 1), date(2026, 9, 30)
    )


def test_recent_window_starts_one_year_before_today():
    """The default recent window favors the last twelve months of news."""
    window = DateRange.recent(date(2026, 11, 27))

    assert window == DateRange(date(2025, 11, 27), date(2026, 11, 27))


def test_widening_keeps_the_end_and_doubles_the_span():
    """A failed search widens towards older news without losing recent ones."""
    window = DateRange(date(2026, 1, 1), date(2026, 12, 31)).widened()

    assert window == DateRange(date(2025, 1, 1), date(2026, 12, 31))


def test_widens_rejects_a_repeated_or_narrower_window():
    """A reformulation must reach further back without dropping newer dates."""
    previous = DateRange(date(2026, 1, 1), date(2026, 12, 31))

    assert previous.widened().widens(previous)
    assert not previous.widens(previous)
    assert not DateRange(date(2025, 1, 1), date(2025, 12, 31)).widens(previous)
    assert not DateRange(date(2020, 1, 1), date(2026, 11, 30)).widens(previous)
