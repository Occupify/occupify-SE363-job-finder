import datetime
import signal
import threading
import pytest
from types import SimpleNamespace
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


def test_scheduler_stop_method_sets_stop_event():
    scheduler = DailyCrawlerScheduler(crawl_fn=MagicMock(), run_time="01:00")
    assert isinstance(scheduler.stop_event, threading.Event)
    assert not scheduler.stop_event.is_set()

    scheduler.running = True
    scheduler.stop()
    assert scheduler.running is False
    assert scheduler.stop_event.is_set()


def test_scheduler_signal_handlers_preserved_after_handle_crawl(monkeypatch, tmp_path):
    """DailyCrawlerScheduler's SIGINT/SIGTERM handlers must remain intact after handle_crawl runs."""
    import crawler.run_crawler as rc
    from crawler.models.job import JobPosting

    class FakeCrawler:
        last_latency_ms = 1.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            yield JobPosting(
                id="ybox:100",
                source="ybox",
                original_id="100",
                url="https://ybox.vn/tuyen-dung/100",
                title="Backend Engineer",
                company_name="Occupify",
            )

        def log_success(self, job, elapsed_ms=0.0):
            pass

    class FakeDedup:
        is_connected = False

        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(rc, "YboxCrawler", FakeCrawler)
    monkeypatch.setattr(rc, "RedisDeduplicator", FakeDedup)
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=tmp_path / "state.json"))

    args = SimpleNamespace(
        verbose=False,
        sqlite=str(tmp_path / "jobs.db"),
        no_embed=True,
        kafka=False,
        kafka_bootstrap="localhost:9092",
        redis_host="localhost",
        redis_port=6379,
        redis_db=0,
        source="ybox",
        role=None,
        delay_min=0.0,
        delay_max=0.0,
        resume=False,
        skip_existing=False,
        limit=1,
        max_pages=1,
        max_age_days=30,
        close_within_days=None,
        max_safety_pages=500,
        expired_retention_days=30,
    )

    observed_sigint_during = []
    observed_sigterm_during = []

    scheduler = None

    def _run_cycle():
        before_int = signal.getsignal(signal.SIGINT)
        before_term = signal.getsignal(signal.SIGTERM)
        # Call without stop_event too — must still restore SIGINT handler
        rc.handle_crawl(args)
        after_int = signal.getsignal(signal.SIGINT)
        after_term = signal.getsignal(signal.SIGTERM)
        observed_sigint_during.append((before_int, after_int))
        observed_sigterm_during.append((before_term, after_term))

        # Trigger SIGTERM handler directly to prove scheduler receives it cleanly
        after_term(signal.SIGTERM, None)

    scheduler = DailyCrawlerScheduler(
        crawl_fn=_run_cycle,
        run_time="01:00",
        run_now=True,
    )
    scheduler.start(max_cycles=2)

    assert len(observed_sigint_during) == 1
    assert observed_sigint_during[0][0] is observed_sigint_during[0][1]
    assert observed_sigterm_during[0][0] is observed_sigterm_during[0][1]
    assert scheduler.running is False
    assert scheduler.stop_event.is_set()


def test_handle_crawl_stops_mid_crawl_when_stop_event_set(monkeypatch, tmp_path):
    """When stop_event is set mid-crawl (e.g. SIGTERM), handle_crawl stops early and preserves handlers."""
    import crawler.run_crawler as rc
    from crawler.models.job import JobPosting

    stop_event = threading.Event()
    yielded_count = 0

    class SlowCrawler:
        last_latency_ms = 1.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            nonlocal yielded_count
            for idx in range(10):
                yielded_count += 1
                if idx == 1:
                    stop_event.set()
                yield JobPosting(
                    id=f"ybox:{idx}",
                    source="ybox",
                    original_id=str(idx),
                    url=f"https://ybox.vn/tuyen-dung/{idx}",
                    title=f"Job {idx}",
                    company_name="Co",
                )

        def log_success(self, job, elapsed_ms=0.0):
            pass

    class FakeDedup:
        is_connected = False

        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(rc, "YboxCrawler", SlowCrawler)
    monkeypatch.setattr(rc, "RedisDeduplicator", FakeDedup)
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=tmp_path / "state.json"))

    sentinel_handler = lambda sig, frame: None
    prev_int = signal.signal(signal.SIGINT, sentinel_handler)
    try:
        args = SimpleNamespace(
            verbose=False,
            sqlite=str(tmp_path / "jobs.db"),
            no_embed=True,
            kafka=False,
            kafka_bootstrap="localhost:9092",
            redis_host="localhost",
            redis_port=6379,
            redis_db=0,
            source="ybox",
            role=None,
            delay_min=0.0,
            delay_max=0.0,
            resume=False,
            skip_existing=False,
            limit=None,
            max_pages=None,
            max_age_days=30,
            close_within_days=None,
            max_safety_pages=500,
            expired_retention_days=30,
        )
        rc.handle_crawl(args, stop_event=stop_event)
        assert signal.getsignal(signal.SIGINT) is sentinel_handler
        assert yielded_count < 10
    finally:
        signal.signal(signal.SIGINT, prev_int)


def test_scheduler_wait_loop_exits_immediately_on_stop():
    """Scheduler waiting for next run wakes immediately when stop() is called."""
    mock_crawl = MagicMock()
    scheduler = DailyCrawlerScheduler(
        crawl_fn=mock_crawl,
        interval_hours=24.0,
        run_now=False,
    )

    def _trigger_stop():
        scheduler.stop()

    timer = threading.Timer(0.05, _trigger_stop)
    timer.start()
    try:
        scheduler.start(max_cycles=1)
    finally:
        timer.cancel()

    assert mock_crawl.call_count == 0
    assert scheduler.running is False
    assert scheduler.stop_event.is_set()


@pytest.mark.parametrize("bad_interval", [0, 0.0, -1, -0.5])
def test_scheduler_rejects_non_positive_interval_hours(bad_interval):
    with pytest.raises(ValueError, match="interval_hours must be positive"):
        DailyCrawlerScheduler(crawl_fn=MagicMock(), interval_hours=bad_interval)


def test_crawler_config_pg_password_defaults_to_empty_when_env_unset(monkeypatch):
    import importlib
    import crawler.config as cfg

    monkeypatch.delenv("PG_PASSWORD", raising=False)
    try:
        reloaded = importlib.reload(cfg)
        assert reloaded.PG_PASSWORD == ""
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)
