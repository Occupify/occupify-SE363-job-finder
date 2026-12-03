from datetime import datetime, timezone, timedelta
from crawler.models.job import JobPosting, SalaryInfo
from crawler.models.freshness import JobFreshnessFilter, parse_date_string


def test_parse_date_string():
    # ISO 8601
    dt = parse_date_string("2026-10-10T18:00:00Z")
    assert dt is not None
    assert dt.year == 2026
    assert dt.month == 10
    assert dt.day == 10

    # Vietnamese dd/mm/yyyy
    dt_vn = parse_date_string("05/11/2026")
    assert dt_vn is not None
    assert dt_vn.year == 2026
    assert dt_vn.month == 11
    assert dt_vn.day == 5

    # Relative
    dt_rel = parse_date_string("2 ngày trước")
    assert dt_rel is not None
    now = datetime.now(timezone.utc)
    assert (now - dt_rel).days >= 1


def test_job_freshness_filter_active():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    job = JobPosting(
        id="test:1",
        source="careerlink",
        original_id="1",
        url="https://example.com/1",
        title="Software Engineer",
        company_name="Acme",
        posted_date="2026-10-05",
        expired_date="2026-10-14T12:00:00Z",  # +3 days, within +7d window
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
    assert is_active
    assert reason == "Active"


def test_job_freshness_filter_expiring_exact_now():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    job = JobPosting(
        id="test:1b",
        source="careerlink",
        original_id="1b",
        url="https://example.com/1b",
        title="Software Engineer",
        company_name="Acme",
        expired_date=now.isoformat(),
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=7)
    assert is_active
    assert reason == "Active"


def test_job_freshness_filter_expiring_6d23h_active():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    exp = now + timedelta(days=6, hours=23)
    job = JobPosting(
        id="test:1c",
        source="careerlink",
        original_id="1c",
        url="https://example.com/1c",
        title="Software Engineer",
        company_name="Acme",
        expired_date=exp.isoformat(),
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=7)
    assert is_active
    assert reason == "Active"


def test_job_freshness_filter_expiring_exact_7d_dropped():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    exp = now + timedelta(days=7)
    job = JobPosting(
        id="test:1d",
        source="careerlink",
        original_id="1d",
        url="https://example.com/1d",
        title="Software Engineer",
        company_name="Acme",
        expired_date=exp.isoformat(),
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=7)
    assert not is_active
    assert "outside +7d window" in reason


def test_job_freshness_filter_expiring_8d_or_more_dropped():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    exp = now + timedelta(days=8)
    job = JobPosting(
        id="test:1e",
        source="careerlink",
        original_id="1e",
        url="https://example.com/1e",
        title="Software Engineer",
        company_name="Acme",
        expired_date=exp.isoformat(),
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=7)
    assert not is_active
    assert "outside +7d window" in reason


def test_job_freshness_filter_default_allows_15_and_30_day_expiry():
    """Default close_within_days=None keeps active jobs expiring 15d and 30d out."""
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    for days_out in (15, 30):
        exp = now + timedelta(days=days_out)
        job = JobPosting(
            id=f"test:default-{days_out}",
            source="careerlink",
            original_id=f"default-{days_out}",
            url=f"https://example.com/default-{days_out}",
            title="Software Engineer",
            company_name="Acme",
            posted_date="2026-10-05",
            expired_date=exp.isoformat(),
            is_closed=False,
        )
        is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
        assert is_active, f"Expected active for +{days_out}d expiry with default close_within_days=None, got: {reason}"
        assert reason == "Active"


def test_job_freshness_filter_close_within_days_none_allows_far_future():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    exp = now + timedelta(days=25)
    job = JobPosting(
        id="test:1f",
        source="careerlink",
        original_id="1f",
        url="https://example.com/1f",
        title="Software Engineer",
        company_name="Acme",
        expired_date=exp.isoformat(),
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=None)
    assert is_active
    assert reason == "Active"


def test_job_freshness_filter_no_expired_date_falls_back_to_posted_date():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    fresh_job = JobPosting(
        id="test:1g",
        source="indeed",
        original_id="1g",
        url="https://example.com/1g",
        title="AI Engineer",
        company_name="Acme",
        posted_date="2026-10-01",  # 10 days ago <= 30
        expired_date=None,
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(fresh_job, max_age_days=30, now=now, close_within_days=7)
    assert is_active
    assert reason == "Active"

    unparseable_exp_job = JobPosting(
        id="test:1h",
        source="indeed",
        original_id="1h",
        url="https://example.com/1h",
        title="AI Engineer",
        company_name="Acme",
        posted_date="2026-08-01",  # 71 days ago > 30
        expired_date="Không xác định",
        is_closed=False,
    )
    is_active2, reason2 = JobFreshnessFilter.is_active(unparseable_exp_job, max_age_days=30, now=now, close_within_days=7)
    assert not is_active2
    assert "Outdated" in reason2


def test_crawler_logger_includes_location(tmp_path):
    from crawler.storage.crawler_logger import CrawlerLogger

    logger = CrawlerLogger("loctest", logs_dir=tmp_path)
    job_with_loc = JobPosting(
        id="loctest:1",
        source="topcv",
        original_id="1",
        url="https://example.com/1",
        title="Backend Dev",
        company_name="Acme",
        locations=["Hồ Chí Minh", "Hà Nội"],
    )
    logger.log_success(job_with_loc, elapsed_ms=10.0)

    job_no_loc = JobPosting(
        id="loctest:2",
        source="topcv",
        original_id="2",
        url="https://example.com/2",
        title="Frontend Dev",
        company_name="Acme",
        locations=[],
    )
    logger.log_success(job_no_loc, elapsed_ms=12.0)

    lines = (tmp_path / "loctest.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert '| url=https://example.com/1 | location="Hồ Chí Minh, Hà Nội"' in lines[0]
    assert '| url=https://example.com/2 | location="N/A"' in lines[1]


def test_five_crawlers_wire_freshness_filter(monkeypatch):
    from unittest.mock import MagicMock
    from crawler.crawlers.topdev import TopDevCrawler
    from crawler.crawlers.job123 import OneTwoThreeJobCrawler
    from crawler.crawlers.jobsgo import JobsGOCrawler
    from crawler.crawlers.vieclam24h import Vieclam24hCrawler
    from crawler.crawlers.ybox import YboxCrawler

    now = datetime.now(timezone.utc)
    active_exp = (now + timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    too_far_exp = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. TopDev
    td = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(td, "sleep", lambda: None)
    monkeypatch.setattr(
        td,
        "get_job_urls",
        lambda **kw: iter([{"id": 1, "title": "Active Dev"}, {"id": 2, "title": "Far Dev"}]),
    )
    td_det_1 = MagicMock(status_code=200)
    td_det_1.json.return_value = {"data": {"id": 1, "title": "Active Dev", "expired_date": active_exp}}
    td_det_2 = MagicMock(status_code=200)
    td_det_2.json.return_value = {"data": {"id": 2, "title": "Far Dev", "expired_date": too_far_exp}}
    monkeypatch.setattr(td, "fetch", lambda url, **kw: td_det_1 if url.endswith("/1") else td_det_2)
    monkeypatch.setattr(
        td.parser,
        "parse",
        lambda d, url="": JobPosting(
            id=f"topdev:{d['id']}",
            source="topdev",
            original_id=str(d["id"]),
            url=url,
            title=d["title"],
            company_name="TD",
            expired_date=d.get("expired_date"),
        ),
    )
    td_jobs = list(td.crawl(max_pages=1, max_age_days=30, close_within_days=7))
    assert [j.original_id for j in td_jobs] == ["1"]

    # 2. 123job, 3. JobsGO, 4. Vieclam24h (JSON-LD HTML responses)
    for cls, src, urls, make_html in [
        (
            OneTwoThreeJobCrawler,
            "123job",
            ["https://123job.vn/viec-lam/a-111", "https://123job.vn/viec-lam/b-222"],
            lambda exp, title: f'<script type="application/ld+json">{{"@type":"JobPosting","title":"{title}","hiringOrganization":{{"name":"Co"}},"validThrough":"{exp}"}}</script>',
        ),
        (
            JobsGOCrawler,
            "jobsgo",
            ["https://jobsgo.vn/viec-lam/a-111.html", "https://jobsgo.vn/viec-lam/b-222.html"],
            lambda exp, title: f'<script type="application/ld+json">{{"@type":"JobPosting","title":"{title}","hiringOrganization":{{"name":"Co"}},"validThrough":"{exp}"}}</script>',
        ),
        (
            Vieclam24hCrawler,
            "vieclam24h",
            ["https://vieclam24h.vn/it/a-id111.html", "https://vieclam24h.vn/it/b-id222.html"],
            lambda exp, title: f'<script type="application/ld+json">{{"@type":"JobPosting","title":"{title}","hiringOrganization":{{"name":"Co"}},"validThrough":"{exp}"}}</script>',
        ),
    ]:
        c = cls(delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(c, "sleep", lambda: None)
        monkeypatch.setattr(c, "get_job_urls", lambda _u=urls, **kw: iter(_u))
        r1 = MagicMock(status_code=200, text=make_html(active_exp, "Active"))
        r2 = MagicMock(status_code=200, text=make_html(too_far_exp, "Far"))
        monkeypatch.setattr(c, "fetch", lambda url, _u=urls, _r1=r1, _r2=r2, **kw: _r1 if url == _u[0] else _r2)
        jobs = list(c.crawl(max_pages=1, max_age_days=30, close_within_days=7))
        assert len(jobs) == 1, f"{src} should filter out job closing outside +7d window"
        assert jobs[0].title == "Active"

    # 5. Ybox
    yb = YboxCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(yb, "sleep", lambda: None)
    edges = [
        {"_id": "6178c488ab8ac546132b7401", "title": "[HCM] Active Job", "timeEnd": active_exp},
        {"_id": "6178c488ab8ac546132b7402", "title": "[HN] Far Job", "timeEnd": too_far_exp},
    ]
    monkeypatch.setattr(yb, "get_job_urls", lambda **kw: iter(edges))
    monkeypatch.setattr(yb, "fetch", lambda url, **kw: None)
    yb_jobs = list(yb.crawl(max_pages=1, max_age_days=30, close_within_days=7))
    assert [j.original_id for j in yb_jobs] == ["6178c488ab8ac546132b7401"]


def test_run_crawler_cli_has_close_within_days_and_kafka(monkeypatch, tmp_path):
    import sys
    import crawler.run_crawler as rc

    captured_kwargs = {}

    class FakeCrawler:
        last_latency_ms = 5.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            captured_kwargs.update(kwargs)
            yield JobPosting(
                id="ybox:1",
                source="ybox",
                original_id="1",
                url="https://ybox.vn/tuyen-dung/1",
                title="Test Job",
                company_name="Test Co",
                locations=["Hồ Chí Minh"],
            )

        def log_success(self, job, elapsed_ms=0.0):
            pass

    monkeypatch.setattr(rc, "YboxCrawler", FakeCrawler)

    class FakeDedup:
        is_connected = False

        def __init__(self, **kw):
            pass

    monkeypatch.setattr(rc, "RedisDeduplicator", FakeDedup)

    sent_records = []

    class FakeProducer:
        def __init__(self, **kwargs):
            pass

        def send(self, topic, value=None, **kwargs):
            sent_records.append((topic, value))

        def flush(self):
            pass

        def close(self):
            pass

    import kafka
    monkeypatch.setattr(kafka, "KafkaProducer", FakeProducer)
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=tmp_path / "state.json"))

    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_crawler.py",
            "crawl",
            "--source",
            "ybox",
            "--sqlite",
            db_path,
            "--limit",
            "1",
            "--close-within-days",
            "5",
            "--kafka",
            "--kafka-bootstrap",
            "localhost:9092",
        ],
    )
    rc.main()
    assert captured_kwargs.get("close_within_days") == 5
    assert len(sent_records) == 1
    assert sent_records[0][0] == "job-posting-stream"
    assert sent_records[0][1]["id"] == "ybox:1"


def test_job_freshness_filter_expired_deadline():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    job = JobPosting(
        id="test:2",
        source="timviec365",
        original_id="2",
        url="https://example.com/2",
        title="DevOps Engineer",
        company_name="Acme",
        posted_date="2026-09-01",
        expired_date="01/10/2026",  # Expired on Oct 1, now is Oct 11
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=60, now=now)
    assert not is_active
    assert "Expired on" in reason


def test_job_freshness_filter_outdated_posted_date():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    job = JobPosting(
        id="test:3",
        source="indeed",
        original_id="3",
        url="https://example.com/3",
        title="AI Engineer",
        company_name="Acme",
        posted_date="2026-08-01",  # 71 days ago, cutoff is 30
        expired_date=None,
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
    assert not is_active
    assert "Outdated" in reason


def test_job_freshness_filter_closed_flag():
    now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    job = JobPosting(
        id="test:4",
        source="itviec",
        original_id="4",
        url="https://example.com/4",
        title="Backend Developer",
        company_name="Acme",
        posted_date="2026-10-10",
        expired_date="2026-11-10",
        is_closed=True,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
    assert not is_active
    assert "closed" in reason


def test_parse_date_string_future_remaining_phrases_and_explicit_past_markers():
    ref_now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)

    # Future remaining-time phrases (days)
    assert parse_date_string("Còn 15 ngày", now=ref_now) == ref_now + timedelta(days=15)
    assert parse_date_string("Còn 35 ngày để ứng tuyển", now=ref_now) == ref_now + timedelta(days=35)
    assert parse_date_string("10 days left", now=ref_now) == ref_now + timedelta(days=10)
    assert parse_date_string("5 days remaining", now=ref_now) == ref_now + timedelta(days=5)
    assert parse_date_string("7 ngày nữa", now=ref_now) == ref_now + timedelta(days=7)
    assert parse_date_string("remaining 3 days", now=ref_now) == ref_now + timedelta(days=3)

    # Future remaining-time phrases (hours)
    assert parse_date_string("Còn 6 giờ", now=ref_now) == ref_now + timedelta(hours=6)
    assert parse_date_string("4 hours left", now=ref_now) == ref_now + timedelta(hours=4)
    assert parse_date_string("2 giờ nữa", now=ref_now) == ref_now + timedelta(hours=2)
    assert parse_date_string("remaining 5 hours", now=ref_now) == ref_now + timedelta(hours=5)

    # Explicit past-tense markers
    assert parse_date_string("2 ngày trước", now=ref_now) == ref_now - timedelta(days=2)
    assert parse_date_string("3 days ago", now=ref_now) == ref_now - timedelta(days=3)
    assert parse_date_string("1 day ago", now=ref_now) == ref_now - timedelta(days=1)
    assert parse_date_string("5 giờ trước", now=ref_now) == ref_now - timedelta(hours=5)
    assert parse_date_string("2 hours ago", now=ref_now) == ref_now - timedelta(hours=2)
    assert parse_date_string("3h trước", now=ref_now) == ref_now - timedelta(hours=3)
    assert parse_date_string("hôm nay", now=ref_now) == ref_now
    assert parse_date_string("hôm qua", now=ref_now) == ref_now - timedelta(days=1)

    # Bare 'ngày' without past/future direction must NOT subtract into the past
    assert parse_date_string("15 ngày", now=ref_now) is None

    # Overflow protection on future phrases
    assert parse_date_string("Còn 999999999999 ngày", now=ref_now) is None
    assert parse_date_string("Còn 999999999999 giờ", now=ref_now) is None

    # Naive now is treated as UTC
    naive_now = datetime(2026, 10, 11, 12, 0, 0)
    assert parse_date_string("Còn 15 ngày", now=naive_now) == ref_now + timedelta(days=15)


def test_job_freshness_filter_keeps_future_remaining_time_jobs_active():
    ref_now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    for phrase in ("Còn 15 ngày", "Còn 35 ngày để ứng tuyển", "10 days left"):
        job = JobPosting(
            id=f"test:rem-{phrase}",
            source="topcv",
            original_id=phrase,
            url="https://example.com/rem",
            title="Backend Engineer",
            company_name="Acme",
            expired_date=phrase,
            is_closed=False,
        )
        is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=ref_now)
        assert is_active is True, f"Expected active for {phrase!r}, got {reason!r}"
        assert reason == "Active"

        # With explicit close_within_days=7, +10d/+15d/+35d must be detected as outside +7d window
        in_window, win_reason = JobFreshnessFilter.is_active(
            job, max_age_days=30, now=ref_now, close_within_days=7
        )
        assert in_window is False
        assert "outside +7d window" in win_reason
