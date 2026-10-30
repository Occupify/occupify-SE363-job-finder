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
        expired_date="2026-11-05",
        is_closed=False,
    )
    is_active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
    assert is_active
    assert reason == "Active"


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
