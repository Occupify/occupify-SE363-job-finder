import datetime
import pytest
from unittest.mock import MagicMock

from crawler.scheduler import DailyCrawlerScheduler


def test_scheduler_time_parsing():
    assert DailyCrawlerScheduler._parse_time("08:00") == (8, 0)
    assert DailyCrawlerScheduler._parse_time("14:30") == (14, 30)
    assert DailyCrawlerScheduler._parse_time("00:00") == (0, 0)
    assert DailyCrawlerScheduler._parse_time("23:59") == (23, 59)
    # Fallback on invalid format
    assert DailyCrawlerScheduler._parse_time("invalid") == (8, 0)
    assert DailyCrawlerScheduler._parse_time("25:00") == (8, 0)


def test_calculate_next_run_daily():
    mock_crawl = MagicMock()
    scheduler = DailyCrawlerScheduler(crawl_fn=mock_crawl, run_time="08:00")

    # Current time before 08:00
    now_before = datetime.datetime(2026, 11, 27, 6, 30, 0)
    next_run = scheduler.calculate_next_run(now_before)
    assert next_run == datetime.datetime(2026, 11, 27, 8, 0, 0)

    # Current time after 08:00 -> should advance to next day
    now_after = datetime.datetime(2026, 11, 27, 9, 30, 0)
    next_run_tomorrow = scheduler.calculate_next_run(now_after)
    assert next_run_tomorrow == datetime.datetime(2026, 11, 28, 8, 0, 0)


def test_calculate_next_run_interval():
    mock_crawl = MagicMock()
    scheduler = DailyCrawlerScheduler(crawl_fn=mock_crawl, interval_hours=24.0)

    now = datetime.datetime(2026, 11, 27, 10, 0, 0)
    next_run = scheduler.calculate_next_run(now)
    assert next_run == datetime.datetime(2026, 11, 28, 10, 0, 0)


def test_run_once_success_and_failure():
    mock_crawl = MagicMock()
    scheduler = DailyCrawlerScheduler(crawl_fn=mock_crawl)

    # Success case
    assert scheduler.run_once() is True
    mock_crawl.assert_called_once()

    # Exception case is trapped and returns False
    failing_crawl = MagicMock(side_effect=RuntimeError("Network error"))
    failing_scheduler = DailyCrawlerScheduler(crawl_fn=failing_crawl)
    assert failing_scheduler.run_once() is False


def test_start_with_run_now_and_max_cycles():
    mock_crawl = MagicMock()
    scheduler = DailyCrawlerScheduler(
        crawl_fn=mock_crawl,
        run_time="08:00",
        run_now=True,
    )
    # Run 1 cycle immediately
    scheduler.start(max_cycles=1)
    assert mock_crawl.call_count == 1
    assert scheduler.running is False
