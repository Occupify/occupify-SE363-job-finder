import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from crawler.crawlers.aniday import AnidayCrawler
from crawler.crawlers.devwork import DevworkCrawler
from crawler.crawlers.job3s import Job3sCrawler
from crawler.crawlers.joboko import JobokoCrawler
from crawler.parsers.aniday import AnidayParser
from crawler.parsers.devwork import DevworkParser
from crawler.parsers.job3s import Job3sParser
from crawler.parsers.joboko import JobokoParser


class InMemoryDedup:
    """Deterministic in-memory deduplicator for Tier 1 unit tests."""

    def __init__(self, initial=None):
        self._seen = set(initial or [])

    def is_seen(self, job_id: str) -> bool:
        return job_id in self._seen

    def add_id(self, job_id: str) -> bool:
        if job_id in self._seen:
            return False
        self._seen.add(job_id)
        return True


def _mock_resp(html: str, status_code: int = 200):
    return SimpleNamespace(status_code=status_code, text=html)


# ---------------------------------------------------------------------------
# Realistic HTML fixtures matching live DOM structures
# ---------------------------------------------------------------------------

def _job3s_card(
    jid: str = "370579",
    title: str = "Tuyển Senior Python Developer Vingroup làm việc tại Hà Nội thu nhập Thỏa thuận",
    company: str = "Vingroup",
    deadline: str = "31/12/2027",
    expired_badge: bool = False,
    salary: str = "20 - 35 triệu",
    exp: str = "2 năm kinh nghiệm",
) -> str:
    badge = '<span data-tooltip="Đã hết hạn">Đã hết hạn</span>' if expired_badge else ""
    return f"""
    <div class="screen2__item">
      <img data-src="https://cdn.job3s.online/logo.png" src="" />
      <div class="screen2__detail">
        <div class="screen2__text">
          <div class="screen2__name">
            <a class="webkit-one" href="https://job3s.ai/viec-lam-python-dev-job{jid}">{title}</a>
          </div>
        </div>
        <div class="screen2__note">
          <a href="https://job3s.ai/company-ntd1"><span>{company}</span></a>
        </div>
        <div class="screen2__time"><span>Hạn nộp: {deadline}</span></div>
        <div class="screen2__wrap">
          <div class="screen2__job">
            {badge}
            <span>{salary}</span>
            <span>{exp}</span>
          </div>
        </div>
      </div>
    </div>
    """


def _joboko_card(
    jid: str = "6868756",
    title: str = "[Hà Nội] Senior Backend Engineer (Python/Go)",
    company: str = "VNPT Technology",
    address: str = "Hà Nội, Hồ Chí Minh",
    salary: str = "25 - 40 triệu VND",
    deadline_iso: str = "2027-12-31T13:50:00",
) -> str:
    return f"""
    <div class="item item-hot" data-jid="{jid}">
      <div class="item-head">
        <h2 class="item-title">
          <a href="/viec-lam-backend-engineer-xvi{jid}">{title}</a>
        </h2>
      </div>
      <div class="item-wrapper">
        <div class="item-logo">
          <img data-lazy="https://i-vn2.joboko.com/logo.jpg" src="data:image/gif;base64," />
        </div>
        <div class="item-info">
          <div class="item-company">
            <span class="text-capitalize">{company}</span>
            <span class="xco xco-jvip"></span>
          </div>
          <div class="item-address"><span>{address}</span></div>
          <div class="item-rate"><span>{salary}</span></div>
        </div>
      </div>
      <div class="fz-13 item-text">
        <ul><li>Thiết kế hệ thống microservices</li></ul>
      </div>
      <div class="item-new-footer">
        <span class="item-date" data-value="{deadline_iso}">31/12/2027</span>
      </div>
    </div>
    """


def _devwork_card(
    jid: str = "10341",
    title: str = "Senior Java Backend Developer",
    company: str = "Công ty Cổ phần Phần mềm Devwork",
    salary: str = "25-35 triệu",
    salary_cls: str = "salaryPrenium",
    location: str = "Hà Nội",
    skills=("Java", "Spring Boot"),
    desc: str = "Phát triển hệ thống backend quy mô lớn.",
) -> str:
    skill_links = "".join(f'<a href="/viec-lam/{s.lower()}">{s}</a>' for s in skills)
    return f"""
    <div class="listing">
      <a href="/viec-lam/{jid}/senior-java-backend-developer">
        <div class="listing-body">
          <div class="listing-logo">
            <img alt="{company}" src="/_ipx/f_webp/https://static.devworks.jp/logo.png" />
          </div>
          <div class="listing-title">
            <h4>{title}</h4>
            <ul class="listing-icons">
              <li class="{salary_cls}"><span>{salary}</span></li>
              <li class="location">{location}</li>
            </ul>
            <div class="skillPrenium">{skill_links}</div>
            <div class="job-description">{desc}</div>
          </div>
        </div>
      </a>
    </div>
    """


def _aniday_card(
    jid: str = "16539",
    title: str = "AI Agents & Data Analytics Engineer",
    salary: str = "$2,000 - 3,000",
    tags=("AI Machine Learning Engineer", "Data engineer"),
    locked: bool = False,
) -> str:
    href_attr = "" if locked else f'href="https://aniday.com/en/job/ai-engineer-{jid}"'
    tag_html = "".join(f'<span class="tag">{t}</span>' for t in tags)
    return f"""
    <div class="job-item-card">
      <div class="job-item-card__job-container">
        <a class="job-item-card__detail" {href_attr}>
          <div class="job-item-card__info">
            <div class="job-item-card__title">
              <h2 class="job-item-card__title-name">{title}</h2>
            </div>
            <div class="job-item-card__salary">{salary}</div>
          </div>
          <div class="job-item-card__tags">{tag_html}</div>
        </a>
        <a class="job-item-card__recruiter-info"><h3>Recruiter</h3></a>
      </div>
    </div>
    """


def _aniday_detail_html(
    jid: str = "16539",
    title: str = "AI Agents & Data Analytics Engineer",
    company: str = "ST Engineering",
    city: str = "Ho Chi Minh",
    valid_through: str = "2027-03-31T00:00",
) -> str:
    payload = {
        "@context": "https://schema.org/",
        "@type": "JobPosting",
        "title": title,
        "description": "Build production AI agents and analytics pipelines in Vietnam.",
        "hiringOrganization": {
            "@type": "Organization",
            "name": company,
            "logo": "https://static.aniday.com/logo.png",
        },
        "jobLocation": {
            "@type": "Place",
            "address": {
                "@type": "PostalAddress",
                "addressLocality": city,
                "addressCountry": "VN",
            },
        },
        "employmentType": "FULL_TIME",
        "datePosted": "2026-12-01",
        "validThrough": valid_through,
        "baseSalary": {
            "@type": "MonetaryAmount",
            "currency": "USD",
            "value": {"@type": "QuantitativeValue", "minValue": 0, "maxValue": 0},
        },
    }
    return f'<html><head><script type="application/ld+json">{json.dumps(payload)}</script></head><body></body></html>'


# ===========================================================================
# 1. Parser Unit Tests (valid, missing optional fields, malformed -> None)
# ===========================================================================

class TestJob3sParser:
    def test_parse_valid_card(self):
        parser = Job3sParser()
        job = parser.parse(_job3s_card())
        assert job is not None
        assert job.id == "job3s:370579"
        assert job.source == "job3s"
        assert job.original_id == "370579"
        assert job.url == "https://job3s.ai/viec-lam-python-dev-job370579"
        assert job.company_name == "Vingroup"
        assert job.locations == ["Hà Nội"]
        assert job.salary.min_value == 20_000_000
        assert job.salary.max_value == 35_000_000
        assert job.expired_date == "31/12/2027"
        assert job.is_closed is False
        assert job.job_level == "Senior"
        assert job.role_category == "software"

    def test_parse_missing_optional_fields(self):
        parser = Job3sParser()
        html = """
        <div class="screen2__item">
          <div class="screen2__name">
            <a href="/viec-lam-devops-job999">DevOps Engineer</a>
          </div>
        </div>
        """
        job = parser.parse(html)
        assert job is not None
        assert job.id == "job3s:999"
        assert job.url == "https://job3s.ai/viec-lam-devops-job999"
        assert job.company_name == "Unknown Company"
        assert job.locations == ["Vietnam"]
        assert job.salary.is_negotiable is True

    def test_parse_expired_badge_sets_is_closed(self):
        parser = Job3sParser()
        job = parser.parse(_job3s_card(expired_badge=True, deadline="03/05/2026"))
        assert job is not None
        assert job.is_closed is True
        assert job.expired_date == "03/05/2026"

    @pytest.mark.parametrize("bad_input", ["", "   ", "<div>no link</div>", None, {}])
    def test_parse_malformed_returns_none(self, bad_input):
        assert Job3sParser().parse(bad_input) is None


class TestJobokoParser:
    def test_parse_valid_card(self):
        parser = JobokoParser()
        job = parser.parse(_joboko_card())
        assert job is not None
        assert job.id == "joboko:6868756"
        assert job.source == "joboko"
        assert job.url == "https://vn.joboko.com/viec-lam-backend-engineer-xvi6868756"
        assert job.company_name == "VNPT Technology"
        assert job.company_logo == "https://i-vn2.joboko.com/logo.jpg"
        assert job.locations == ["Hà Nội", "Hồ Chí Minh"]
        assert job.salary.min_value == 25_000_000
        assert job.salary.max_value == 40_000_000
        assert job.expired_date == "2027-12-31T13:50:00"
        assert "microservices" in job.description_text
        assert job.job_level == "Senior"
        assert job.role_category == "software"

    def test_parse_missing_optional_fields(self):
        parser = JobokoParser()
        html = """
        <div class="item">
          <h2 class="item-title"><a href="/viec-lam-qa-xvi12345">QA Tester</a></h2>
        </div>
        """
        job = parser.parse(html)
        assert job is not None
        assert job.id == "joboko:12345"
        assert job.company_name == "Unknown Company"
        assert job.locations == ["Vietnam"]
        assert job.salary.is_negotiable is True

    @pytest.mark.parametrize("bad_input", ["", "<div>empty</div>", None, {}])
    def test_parse_malformed_returns_none(self, bad_input):
        assert JobokoParser().parse(bad_input) is None


class TestDevworkParser:
    def test_parse_valid_card(self):
        parser = DevworkParser()
        job = parser.parse(_devwork_card())
        assert job is not None
        assert job.id == "devwork:10341"
        assert job.source == "devwork"
        assert job.url == "https://devwork.vn/viec-lam/10341/senior-java-backend-developer"
        assert job.company_name == "Công ty Cổ phần Phần mềm Devwork"
        assert job.company_logo == "https://static.devworks.jp/logo.png"
        assert job.locations == ["Hà Nội"]
        assert job.salary.min_value == 25_000_000
        assert job.salary.max_value == 35_000_000
        assert job.skills == ["Java", "Spring Boot"]
        assert "backend" in job.description_text.lower()
        assert job.job_level == "Senior"

    def test_parse_missing_optional_fields(self):
        parser = DevworkParser()
        html = """
        <div class="listing">
          <a href="/viec-lam/777/frontend-dev">
            <div class="listing-title"><h4>Frontend Developer</h4></div>
          </a>
        </div>
        """
        job = parser.parse(html)
        assert job is not None
        assert job.id == "devwork:777"
        assert job.company_name == "Unknown Company"
        assert job.locations == ["Vietnam"]
        assert job.skills == []

    @pytest.mark.parametrize("bad_input", ["", "<div class='listing'></div>", None, {}])
    def test_parse_malformed_returns_none(self, bad_input):
        assert DevworkParser().parse(bad_input) is None


class TestAnidayParser:
    def test_parse_valid_card(self):
        parser = AnidayParser()
        job = parser.parse(_aniday_card())
        assert job is not None
        assert job.id == "aniday:16539"
        assert job.source == "aniday"
        assert job.url == "https://aniday.com/en/job/ai-engineer-16539"
        assert job.company_name == "Aniday Client"
        assert job.locations == ["Vietnam"]
        assert job.salary.currency == "USD"
        assert job.salary.min_value == 2000.0
        assert job.salary.max_value == 3000.0
        assert "Data engineer" in job.skills
        assert job.role_category == "ai"

    def test_parse_locked_card_returns_none(self):
        assert AnidayParser().parse(_aniday_card(locked=True)) is None

    def test_parse_detail_json_ld(self):
        parser = AnidayParser()
        url = "https://aniday.com/en/job/ai-engineer-16539"
        job = parser.parse(_aniday_detail_html(), url=url, card_skills=["Python"])
        assert job is not None
        assert job.id == "aniday:16539"
        assert job.company_name == "ST Engineering"
        assert job.locations == ["Ho Chi Minh"]
        assert job.posted_date == "2026-12-01"
        assert job.expired_date == "2027-03-31T00:00"
        assert "Python" in job.skills
        assert "AI agents" in job.description_text

    @pytest.mark.parametrize("bad_input", ["", "<div>no job</div>", None, {}])
    def test_parse_malformed_returns_none(self, bad_input):
        assert AnidayParser().parse(bad_input) is None


# ===========================================================================
# 2. Crawler Unit Tests (pagination, duplicate-page stop, dedup, limit, resilience)
# ===========================================================================

def _build_crawler_fixture(crawler_cls):
    if crawler_cls is Job3sCrawler:
        p1 = f"<html><body>{_job3s_card('101')}{_job3s_card('102')}</body></html>"
        p2 = f"<html><body>{_job3s_card('103')}{_job3s_card('104')}</body></html>"
        bad_p1 = f"<html><body><div class='screen2__item'>broken</div>{_job3s_card('101')}</body></html>"
        return p1, p2, bad_p1, "job3s:101"
    if crawler_cls is JobokoCrawler:
        p1 = f"<html><body><div class='nw-job-list__list'>{_joboko_card('101')}{_joboko_card('102')}</div></body></html>"
        p2 = f"<html><body><div class='nw-job-list__list'>{_joboko_card('103')}{_joboko_card('104')}</div></body></html>"
        bad_p1 = f"<html><body><div class='nw-job-list__list'><div class='item'>bad</div>{_joboko_card('101')}</div></body></html>"
        return p1, p2, bad_p1, "joboko:101"
    if crawler_cls is DevworkCrawler:
        p1 = f"<html><body>{_devwork_card('101')}{_devwork_card('102')}</body></html>"
        p2 = f"<html><body>{_devwork_card('103')}{_devwork_card('104')}</body></html>"
        bad_p1 = f"<html><body><div class='listing'>bad</div>{_devwork_card('101')}</body></html>"
        return p1, p2, bad_p1, "devwork:101"
    if crawler_cls is AnidayCrawler:
        p1 = f"<html><body>{_aniday_card('101')}{_aniday_card('102')}</body></html>"
        p2 = f"<html><body>{_aniday_card('103')}{_aniday_card('104')}</body></html>"
        bad_p1 = f"<html><body>{_aniday_card('999', locked=True)}{_aniday_card('101')}</body></html>"
        return p1, p2, bad_p1, "aniday:101"
    raise ValueError(crawler_cls)


ALL_CRAWLERS = [Job3sCrawler, JobokoCrawler, DevworkCrawler, AnidayCrawler]


@pytest.mark.parametrize("crawler_cls", ALL_CRAWLERS)
def test_crawler_multi_page_pagination_and_callbacks(crawler_cls):
    p1, p2, _, _ = _build_crawler_fixture(crawler_cls)
    crawler = crawler_cls(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()
    pages_started = []

    def fake_fetch(url, **kwargs):
        if "page=1" in url or "p=1" in url:
            return _mock_resp(p1)
        if "page=2" in url or "p=2" in url:
            return _mock_resp(p2)
        if "/en/job/" in url:
            return _mock_resp(_aniday_detail_html())
        return _mock_resp("<html><body></body></html>")

    crawler.fetch = MagicMock(side_effect=fake_fetch)
    jobs = list(crawler.crawl(max_pages=2, on_page_start=pages_started.append))

    assert pages_started == [1, 2]
    assert len(jobs) == 4
    assert len({j.id for j in jobs}) == 4
    assert all(j.source == crawler_cls.source for j in jobs)


@pytest.mark.parametrize("crawler_cls", ALL_CRAWLERS)
def test_crawler_stops_early_on_duplicate_page(crawler_cls):
    p1, _, _, _ = _build_crawler_fixture(crawler_cls)
    crawler = crawler_cls(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()
    pages_started = []

    def fake_fetch(url, **kwargs):
        if "/en/job/" in url:
            return _mock_resp(_aniday_detail_html())
        return _mock_resp(p1)

    crawler.fetch = MagicMock(side_effect=fake_fetch)
    jobs = list(crawler.crawl(max_pages=5, on_page_start=pages_started.append))

    # Page 1 yields 2 new jobs; page 2 repeats page 1 -> 0 new items -> stops immediately
    assert pages_started == [1, 2]
    assert len(jobs) == 2


@pytest.mark.parametrize("crawler_cls", ALL_CRAWLERS)
def test_crawler_respects_existing_ids_and_limit(crawler_cls):
    p1, p2, _, first_id = _build_crawler_fixture(crawler_cls)
    crawler = crawler_cls(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()

    def fake_fetch(url, **kwargs):
        if "page=1" in url or "p=1" in url:
            return _mock_resp(p1)
        if "page=2" in url or "p=2" in url:
            return _mock_resp(p2)
        if "/en/job/" in url:
            return _mock_resp(_aniday_detail_html())
        return _mock_resp("<html><body></body></html>")

    crawler.fetch = MagicMock(side_effect=fake_fetch)
    jobs = list(crawler.crawl(limit=2, max_pages=3, existing_ids={first_id}))

    assert len(jobs) == 2
    assert first_id not in {j.id for j in jobs}


@pytest.mark.parametrize("crawler_cls", ALL_CRAWLERS)
def test_crawler_malformed_card_and_http_error_resilience(crawler_cls):
    _, _, bad_p1, expected_id = _build_crawler_fixture(crawler_cls)
    crawler = crawler_cls(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()

    # 1. Malformed card mixed with valid card -> skips bad card, yields valid card
    def fake_fetch(url, **kwargs):
        if "page=1" in url or "p=1" in url:
            return _mock_resp(bad_p1)
        if "/en/job/" in url:
            return _mock_resp("not valid json-ld", status_code=500)
        return _mock_resp("", status_code=500)

    crawler.fetch = MagicMock(side_effect=fake_fetch)
    jobs = list(crawler.crawl(max_pages=2))
    assert [j.id for j in jobs] == [expected_id]

    # 2. HTTP failure on page 1 -> yields 0 without crashing
    crawler2 = crawler_cls(redis_dedup=InMemoryDedup())
    crawler2.fetch = MagicMock(return_value=_mock_resp("Server Error", status_code=500))
    assert list(crawler2.crawl(max_pages=2)) == []


def test_job3s_crawler_filters_expired_jobs():
    html = f"<html><body>{_job3s_card('201', expired_badge=True, deadline='01/01/2025')}{_job3s_card('202', expired_badge=False, deadline='31/12/2027')}</body></html>"
    crawler = Job3sCrawler(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()
    crawler.fetch = MagicMock(return_value=_mock_resp(html))

    jobs = list(crawler.crawl(max_pages=1))
    assert [j.id for j in jobs] == ["job3s:202"]


# ===========================================================================
# 3. Stage 6 Remediation Tests (SSRF, sleep pacing, ID drift, no dup log_success)
# ===========================================================================


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "https://evil.com/en/job/fake-16539",
        "file:///etc/passwd",
    ],
)
def test_aniday_enrich_rejects_off_origin_ssrf_url(bad_url):
    crawler = AnidayCrawler(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()
    crawler.fetch = MagicMock()

    card = AnidayParser().parse(_aniday_card("16539"))
    assert card is not None
    card.url = bad_url

    result = crawler._enrich_from_detail(card)
    assert result is card
    assert crawler.fetch.call_count == 0
    assert crawler.sleep.call_count == 0


def test_aniday_enrich_calls_sleep_before_fetch_and_preserves_canonical_id():
    crawler = AnidayCrawler(redis_dedup=InMemoryDedup())
    events = []

    crawler.sleep = MagicMock(side_effect=lambda: events.append("sleep"))

    # Detail JSON-LD reports a conflicting identifier.value
    payload = {
        "@context": "https://schema.org/",
        "@type": "JobPosting",
        "identifier": {"@type": "PropertyValue", "value": "DRIFTED-99999"},
        "title": "AI Agents & Data Analytics Engineer",
        "description": "Enriched description.",
        "hiringOrganization": {"@type": "Organization", "name": "ST Engineering"},
        "jobLocation": {"@type": "Place", "address": {"addressLocality": "Ho Chi Minh"}},
        "datePosted": "2026-12-01",
        "validThrough": "2027-03-31T00:00",
    }
    detail_html = f'<html><script type="application/ld+json">{json.dumps(payload)}</script></html>'

    def fake_fetch(url, **kwargs):
        events.append("fetch")
        return _mock_resp(detail_html)

    crawler.fetch = MagicMock(side_effect=fake_fetch)

    card = AnidayParser().parse(_aniday_card("16539"))
    assert card is not None
    enriched = crawler._enrich_from_detail(card)

    assert events == ["sleep", "fetch"]
    assert enriched.original_id == "16539"
    assert enriched.id == "aniday:16539"
    assert enriched.company_name == "ST Engineering"


@pytest.mark.parametrize("crawler_cls", ALL_CRAWLERS)
def test_new_crawlers_do_not_call_log_success_inside_crawl(crawler_cls):
    p1, _, _, _ = _build_crawler_fixture(crawler_cls)
    crawler = crawler_cls(redis_dedup=InMemoryDedup())
    crawler.sleep = MagicMock()
    crawler.log_success = MagicMock()

    def fake_fetch(url, **kwargs):
        if "/en/job/" in url:
            return _mock_resp(_aniday_detail_html())
        return _mock_resp(p1)

    crawler.fetch = MagicMock(side_effect=fake_fetch)
    jobs = list(crawler.crawl(max_pages=1))

    assert len(jobs) == 2
    assert crawler.log_success.call_count == 0
