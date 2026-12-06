import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from crawler.config import DEFAULT_HEADERS
from crawler.crawlers.base import BaseCrawler
from crawler.crawlers.careerlink import CareerLinkCrawler
from crawler.crawlers.careerviet import CareerVietCrawler
from crawler.crawlers.glints import GlintsCrawler
from crawler.crawlers.ybox import YboxCrawler
from crawler.parsers.careerlink import CareerLinkParser, is_robot_challenge
from crawler.parsers.glints import GlintsParser
from crawler.parsers.ybox import YboxParser


class _InMemoryDedup:
    def __init__(self):
        self.seen = set()

    def is_seen(self, job_id: str) -> bool:
        return job_id in self.seen

    def add_id(self, job_id: str) -> bool:
        if job_id in self.seen:
            return False
        self.seen.add(job_id)
        return True


def _make_resp(status_code: int = 200, text: str = "", headers=None, json_data=None):
    resp = SimpleNamespace(
        status_code=status_code,
        text=text,
        headers=headers or {},
    )
    if json_data is not None:
        resp.json = lambda: json_data
    else:
        resp.json = lambda: json.loads(text) if text else {}
    return resp


class _DummyCrawler(BaseCrawler):
    source = "dummy"

    def crawl(self, **kwargs):
        yield from ()


# ---------------------------------------------------------------------------
# 1. BaseCrawler: impersonated UA preservation & Cloudflare 403 fail-fast
# ---------------------------------------------------------------------------


def test_base_crawler_preserves_curl_cffi_ua():
    crawler = _DummyCrawler(impersonate="chrome124", delay_min=0.0, delay_max=0.0)
    # _init_session must only apply Accept / Accept-Language from DEFAULT_HEADERS,
    # never clobbering curl_cffi's impersonated User-Agent.
    session_headers_lower = {k.lower(): v for k, v in crawler.session.headers.items()}
    assert session_headers_lower.get("user-agent") != DEFAULT_HEADERS["User-Agent"]
    assert "accept-language" in session_headers_lower


def test_base_crawler_fails_fast_on_cf_mitigated_403(monkeypatch):
    crawler = _DummyCrawler(impersonate="chrome124", max_retries=3, delay_min=0.0, delay_max=0.0)
    sleep_calls = []
    monkeypatch.setattr("crawler.crawlers.base.time.sleep", lambda s: sleep_calls.append(s))

    get_calls = []

    def fake_get(url, **kwargs):
        get_calls.append(url)
        return _make_resp(
            status_code=403,
            text="<html><title>Just a moment...</title></html>",
            headers={"cf-mitigated": "challenge"},
        )

    monkeypatch.setattr(crawler.session, "get", fake_get)

    resp = crawler.fetch("https://example.com/jobs")
    assert resp is not None
    assert resp.status_code == 403
    assert len(get_calls) == 1
    assert sleep_calls == []


# ---------------------------------------------------------------------------
# 2. Glints: dict/str/None location & malformed salaries + error isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "city_val,country_val,expected_loc",
    [
        ({"id": "c1", "name": "Ho Chi Minh City"}, {"code": "VN", "name": "Vietnam"}, "Ho Chi Minh City"),
        ("Hà Nội", "VN", "Hà Nội"),
        (None, {"code": "VN", "name": "Vietnam"}, "Vietnam"),
    ],
)
def test_glints_parser_handles_city_types(city_val, country_val, expected_loc):
    parser = GlintsParser()
    raw = {
        "id": "job-123",
        "title": "Backend Engineer",
        "company": {"name": "Acme VN", "logo": "logo.png"},
        "city": city_val,
        "country": country_val,
        "countryCode": None,
        "salaries": [
            "not-a-dict",
            {"minAmount": "invalid", "maxAmount": None, "CurrencyCode": "VND"},
            {"minAmount": 15000000, "maxAmount": 25000000, "CurrencyCode": "VND"},
        ],
        "skills": [{"name": "Python"}, "FastAPI", None],
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    posting = parser.parse(raw)
    assert posting is not None
    assert posting.id == "glints:job-123"
    assert expected_loc in posting.locations
    assert posting.salary.is_negotiable is False
    assert posting.salary.min_value == 15000000.0
    assert posting.salary.max_value == 25000000.0
    assert posting.skills == ["Python", "FastAPI"]


def test_glints_parser_nested_location_and_malformed_salaries():
    parser = GlintsParser()
    raw = {
        "id": "job-456",
        "title": "Data Engineer",
        "company": None,
        "city": None,
        "country": None,
        "countryCode": None,
        "location": {
            "name": "Quận Cầu Giấy",
            "formattedName": "Quận Cầu Giấy",
            "parents": [{"name": "Hà Nội", "formattedName": "Hà Nội"}],
        },
        "salaries": [{"minAmount": "bad", "maxAmount": "bad", "CurrencyCode": None}],
    }
    posting = parser.parse(raw)
    assert posting is not None
    assert posting.company_name == "Unknown Company"
    assert "Quận Cầu Giấy" in posting.locations
    assert "Hà Nội" in posting.locations
    assert posting.salary.is_negotiable is True


def test_glints_crawler_isolates_per_job_parse_errors(monkeypatch):
    crawler = GlintsCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    now_iso = datetime.now(timezone.utc).isoformat()
    next_data = {
        "props": {
            "pageProps": {
                "initialJobs": {
                    "jobsInPage": [
                        {"id": "bad-1", "title": "Exploding Job"},
                        {
                            "id": "good-2",
                            "title": "Valid Software Engineer",
                            "company": {"name": "Good Co"},
                            "city": {"name": "Hà Nội"},
                            "createdAt": now_iso,
                        },
                    ]
                }
            }
        }
    }
    html = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script>'
    monkeypatch.setattr(crawler, "fetch", lambda url, **kw: _make_resp(200, text=html))

    real_parse = crawler.parser.parse

    def flaky_parse(raw_job, *args, **kwargs):
        if raw_job.get("id") == "bad-1":
            raise RuntimeError("simulated parser crash")
        return real_parse(raw_job, *args, **kwargs)

    monkeypatch.setattr(crawler.parser, "parse", flaky_parse)

    jobs = list(crawler.crawl(limit=5, max_pages=1))
    assert len(jobs) == 1
    assert jobs[0].id == "glints:good-2"


# ---------------------------------------------------------------------------
# 3. CareerViet: path-based -trang-{page}-vi.html pagination & duplicate stop
# ---------------------------------------------------------------------------


def test_careerviet_pagination_urls_and_duplicate_stop(monkeypatch):
    crawler = CareerVietCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    assert crawler._build_page_url(1) == "https://careerviet.vn/viec-lam/cntt-phan-mem-c26-vi.html"
    assert crawler._build_page_url(2) == "https://careerviet.vn/viec-lam/cntt-phan-mem-c26-trang-2-vi.html"
    assert crawler._build_page_url(1, query="python") == "https://careerviet.vn/viec-lam/python-k-vi.html"
    assert crawler._build_page_url(3, query="python") == "https://careerviet.vn/viec-lam/python-k-trang-3-vi.html"

    fetched_urls = []
    page1_html = """
    <div class="job-item">
        <a class="job_link" href="/vi/tim-viec-lam/python-dev.AAA111.html">Python Developer</a>
        <a class="company-name">Alpha Tech</a>
        <div class="location">Hồ Chí Minh</div>
    </div>
    """
    page2_html = """
    <div class="job-item">
        <a class="job_link" href="/vi/tim-viec-lam/go-dev.BBB222.html">Go Developer</a>
        <a class="company-name">Beta Tech</a>
        <div class="location">Hà Nội</div>
    </div>
    """

    def fake_fetch(url, **kwargs):
        fetched_urls.append(url)
        if url.endswith("cntt-phan-mem-c26-vi.html"):
            return _make_resp(200, text=page1_html)
        if url.endswith("cntt-phan-mem-c26-trang-2-vi.html"):
            return _make_resp(200, text=page2_html)
        # Page 3 repeats page 2 -> must stop cleanly on duplicate page
        return _make_resp(200, text=page2_html)

    monkeypatch.setattr(crawler, "fetch", fake_fetch)

    jobs = list(crawler.crawl(limit=10, max_pages=5))
    assert [j.id for j in jobs] == ["careerviet:AAA111", "careerviet:BBB222"]
    assert fetched_urls == [
        "https://careerviet.vn/viec-lam/cntt-phan-mem-c26-vi.html",
        "https://careerviet.vn/viec-lam/cntt-phan-mem-c26-trang-2-vi.html",
        "https://careerviet.vn/viec-lam/cntt-phan-mem-c26-trang-3-vi.html",
    ]


# ---------------------------------------------------------------------------
# 4. CareerLink: chrome124 pin & robot-check / CAPTCHA rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "challenge_html",
    [
        "<html><body><h1>Xác nhận bạn không phải robot</h1></body></html>",
        "<html><body>Please verify you are human to continue</body></html>",
        "<html><head><title>Just a moment...</title></head><body>cf-challenge</body></html>",
        '<html><body><div class="g-recaptcha" data-sitekey="abc"></div></body></html>',
    ],
)
def test_careerlink_parser_rejects_robot_challenge(challenge_html):
    assert is_robot_challenge(challenge_html) is True
    parser = CareerLinkParser()
    assert parser.parse(challenge_html, url="https://www.careerlink.vn/tim-viec-lam/dev/123456") is None


def test_careerlink_crawler_chrome124_and_halts_on_robot_challenge(monkeypatch):
    crawler = CareerLinkCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    assert crawler.impersonate == "chrome124"

    sleep_mock = MagicMock()
    monkeypatch.setattr(crawler, "sleep", sleep_mock)

    # Case A: robot-check on listing page -> 0 jobs, 0 sleeps, 1 fetch
    list_calls = []

    def fake_fetch_list_captcha(url, **kw):
        list_calls.append(url)
        return _make_resp(200, text="<html><body>Xác nhận bạn không phải robot</body></html>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch_list_captcha)
    assert list(crawler.crawl(limit=5, max_pages=3)) == []
    assert len(list_calls) == 1
    assert sleep_mock.call_count == 0

    # Case B: robot-check on first detail page -> stops immediately without fetching remaining jobs
    detail_calls = []
    list_html = """
    <a href="/tim-viec-lam/python-dev/111111">Job 1</a>
    <a href="/tim-viec-lam/java-dev/222222">Job 2</a>
    <a href="/tim-viec-lam/go-dev/333333">Job 3</a>
    """

    def fake_fetch_detail_captcha(url, **kw):
        detail_calls.append(url)
        if "/viec-lam/" in url:
            return _make_resp(200, text=list_html)
        return _make_resp(200, text="<html><body>Xác nhận bạn không phải robot</body></html>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch_detail_captcha)
    assert list(crawler.crawl(limit=5, max_pages=1)) == []
    # Only 1 listing fetch + 1 detail fetch (did NOT fetch 222222 or 333333)
    assert len(detail_calls) == 2


# ---------------------------------------------------------------------------
# 5. Ybox: live https://ybox.vn/tuyen-dung SSR + DOM/JSON-LD fallback
# ---------------------------------------------------------------------------


def test_ybox_crawler_uses_live_url_not_cdn_api(monkeypatch):
    crawler = YboxCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    now_iso = datetime.now(timezone.utc).isoformat()
    list_state = {
        "app": {
            "initialPosts": {
                "NewestPosts": {
                    "edges": [
                        {
                            "_id": "6b113f0bb7a5fa31ce56d156",
                            "title": "[HN/HCM] Công Ty ABC Tuyển Dụng Python Engineer 2026",
                            "summary": "Mô tả công việc Python Engineer",
                            "publishedAt": now_iso,
                            "deadline": "2026-12-31T16:59:59.000Z",
                        }
                    ]
                },
                "HighlightPosts": {"edges": []},
                "SelectivePosts": {"edges": []},
            }
        }
    }
    detail_state = {
        "SinglePostPage": {
            "post": {
                "_id": "6b113f0bb7a5fa31ce56d156",
                "title": "[HN/HCM] Công Ty ABC Tuyển Dụng Python Engineer 2026",
                "slug": "hn-hcm-cong-ty-abc-python-engineer",
                "nameCompany": "Công Ty ABC",
                "content": "<p>Xây dựng hệ thống backend Python</p>",
                "publishedAt": now_iso,
                "deadlineNumber": 1798736399000,
            }
        }
    }

    list_html = f"<html><script>window.__INITIAL_STATE__ = {json.dumps(list_state)};</script></html>"
    detail_html = f"<html><script>window.__INITIAL_STATE__ = {json.dumps(detail_state)};</script></html>"

    fetched_urls = []

    def fake_fetch(url, **kwargs):
        fetched_urls.append(url)
        assert "cdn-api.ybox.vn" not in url
        if url.rstrip("/") == "https://ybox.vn/tuyen-dung" or "?page=" in url:
            return _make_resp(200, text=list_html)
        return _make_resp(200, text=detail_html)

    monkeypatch.setattr(crawler, "fetch", fake_fetch)

    jobs = list(crawler.crawl(limit=5, max_pages=3))
    assert len(jobs) == 1
    assert jobs[0].id == "ybox:6b113f0bb7a5fa31ce56d156"
    assert jobs[0].company_name == "Công Ty ABC"
    assert "Hà Nội" in jobs[0].locations
    assert "Hồ Chí Minh" in jobs[0].locations
    assert jobs[0].posted_date == now_iso
    assert jobs[0].expired_date is not None
    # Stopped after page 2 returned only duplicate IDs
    assert "https://ybox.vn/tuyen-dung" in fetched_urls
    assert all("cdn-api.ybox.vn" not in u for u in fetched_urls)


def test_ybox_parser_jsonld_and_dom_fallbacks_and_js_date():
    parser = YboxParser()

    # 1. JS Date string normalization in __INITIAL_STATE__
    ssr_html = (
        '<html><script>window.__INITIAL_STATE__ = {"SinglePostPage":{"post":{'
        '"_id":"6b113f0bb7a5fa31ce56d156",'
        '"title":"[ĐN] FPT Tuyển Dụng Dev",'
        '"nameCompany":"FPT",'
        '"publishedAt":"Thu Dec 03 2026 17:06:03 GMT+0700 (Indochina Time)",'
        '"deadline":"2026-12-31T16:59:59.000Z",'
        '"content":"<p>Backend role</p>"'
        '}}};</script></html>'
    )
    job_ssr = parser.parse(ssr_html, url="https://ybox.vn/tuyen-dung/6b113f0bb7a5fa31ce56d156")
    assert job_ssr is not None
    assert job_ssr.posted_date == "2026-12-03T17:06:03+07:00"
    assert "Đà Nẵng" in job_ssr.locations

    # 2. JSON-LD fallback when __INITIAL_STATE__ is absent
    jsonld_html = """
    <html><head>
      <script type="application/ld+json">
      {
        "@type": "JobPosting",
        "title": "[HCM] Startup XYZ Tuyển Dụng Frontend",
        "hiringOrganization": {"name": "Startup XYZ"},
        "description": "<p>React + TypeScript</p>",
        "datePosted": "2026-12-01T00:00:00Z",
        "validThrough": "2026-12-30T00:00:00Z"
      }
      </script>
    </head><body></body></html>
    """
    job_ld = parser.parse(jsonld_html, url="https://ybox.vn/tuyen-dung/6b113f0bb7a5fa31ce56d999")
    assert job_ld is not None
    assert job_ld.id == "ybox:6b113f0bb7a5fa31ce56d999"
    assert job_ld.company_name == "Startup XYZ"
    assert job_ld.posted_date == "2026-12-01T00:00:00Z"
    assert "Hồ Chí Minh" in job_ld.locations

    # 3. DOM fallback when both __INITIAL_STATE__ and JSON-LD are absent
    dom_html = """
    <html><body>
      <h1>[Remote] Công Ty Delta Tuyển Dụng QA Intern</h1>
      <time datetime="2026-12-02T08:00:00Z">02/12/2026</time>
      <article>Kiểm thử phần mềm web và mobile.</article>
    </body></html>
    """
    job_dom = parser.parse(dom_html, url="https://ybox.vn/tuyen-dung/6b113f0bb7a5fa31ce56d888")
    assert job_dom is not None
    assert job_dom.company_name == "Công Ty Delta"
    assert job_dom.posted_date == "2026-12-02T08:00:00Z"
    assert "Remote" in job_dom.locations
    assert "Kiểm thử phần mềm" in job_dom.description_text


# ---------------------------------------------------------------------------
# 6. Stage 6 Remediation: SSRF origin checks & Ybox null-section guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,allowed,expected",
    [
        ("https://careerlink.vn/tim-viec-lam/dev/123", {"careerlink.vn", "www.careerlink.vn"}, True),
        ("HTTP://WWW.CAREERLINK.VN/tim-viec-lam/dev/123", {"careerlink.vn", "www.careerlink.vn"}, True),
        ("http://169.254.169.254/latest/meta-data/", {"careerlink.vn", "www.careerlink.vn"}, False),
        ("https://evil.com/tim-viec-lam/dev/123", {"careerlink.vn", "www.careerlink.vn"}, False),
        ("https://careerlink.vn.evil.com/tim-viec-lam/dev/123", {"careerlink.vn", "www.careerlink.vn"}, False),
        ("file:///etc/passwd", {"careerlink.vn"}, False),
        ("javascript:alert(1)", {"careerlink.vn"}, False),
        ("", {"careerlink.vn"}, False),
    ],
)
def test_base_crawler_is_allowed_url(url, allowed, expected):
    assert BaseCrawler.is_allowed_url(url, allowed) is expected


def test_careerlink_crawler_rejects_off_origin_detail_url(monkeypatch):
    crawler = CareerLinkCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    sleep_mock = MagicMock()
    monkeypatch.setattr(crawler, "sleep", sleep_mock)

    list_html = """
    <a href="http://169.254.169.254/tim-viec-lam/aws-meta/111111">Meta</a>
    <a href="https://evil.com/tim-viec-lam/phish/222222">Evil</a>
    """
    fetched_urls = []

    def fake_fetch(url, **kw):
        fetched_urls.append(url)
        return _make_resp(200, text=list_html)

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    jobs = list(crawler.crawl(limit=5, max_pages=1))
    assert jobs == []
    assert len(fetched_urls) == 1
    assert sleep_mock.call_count == 0


def test_ybox_crawler_rejects_off_origin_detail_url(monkeypatch):
    crawler = YboxCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    sleep_mock = MagicMock()
    monkeypatch.setattr(crawler, "sleep", sleep_mock)

    list_state = {
        "app": {
            "initialPosts": {
                "NewestPosts": {
                    "edges": [
                        {"_id": "id-ssrf-1", "title": "Meta", "url": "http://169.254.169.254/latest/meta-data"},
                        {"_id": "id-ssrf-2", "title": "Evil", "url": "https://evil.com/tuyen-dung/fake"},
                    ]
                }
            }
        }
    }
    list_html = f"<html><script>window.__INITIAL_STATE__ = {json.dumps(list_state)};</script></html>"
    fetched_urls = []

    def fake_fetch(url, **kw):
        fetched_urls.append(url)
        return _make_resp(200, text=list_html)

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    jobs = list(crawler.crawl(limit=5, max_pages=1))
    assert jobs == []
    assert fetched_urls == ["https://ybox.vn/tuyen-dung"]
    assert all("169.254.169.254" not in u and "evil.com" not in u for u in fetched_urls)


@pytest.mark.parametrize(
    "state_payload",
    [
        {"app": None},
        {"app": {"initialPosts": None}},
        {"app": {"initialPosts": {"NewestPosts": None, "HighlightPosts": None}}},
    ],
)
def test_ybox_crawler_handles_null_initial_state_sections(state_payload):
    crawler = YboxCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    html = f"<html><script>window.__INITIAL_STATE__ = {json.dumps(state_payload)};</script></html>"
    edges = crawler._extract_edges_from_response(_make_resp(200, text=html))
    assert edges == []


def test_ybox_parser_handles_null_single_post_page():
    parser = YboxParser()
    html = '<html><script>window.__INITIAL_STATE__ = {"SinglePostPage": null};</script></html>'
    assert parser.parse(html, url="https://ybox.vn/tuyen-dung/6b113f0bb7a5fa31ce56d156") is None


def test_topdev_stops_early_after_3_consecutive_seen_pages(monkeypatch):
    from crawler.crawlers.topdev import TopDevCrawler

    td = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(td, "sleep", lambda: None)
    pages_fetched = []

    def fake_fetch(url, **kw):
        page = int(url.split("page=")[1].split("&")[0])
        pages_fetched.append(page)
        payload = {"data": [{"id": page * 100 + 1, "title": f"Old Job {page}"}]}
        return SimpleNamespace(status_code=200, json=lambda _p=payload: _p, text="", headers={})

    monkeypatch.setattr(td, "fetch", fake_fetch)
    # Mark all jobs across pages 1..10 as already existing in DB
    existing = {f"topdev:{p * 100 + 1}" for p in range(1, 11)}
    jobs = list(td.crawl(max_pages=10, existing_ids=existing))
    assert jobs == []
    # Page 1, 2, 3 yield 0 new -> when page 4 starts, 3 consecutive empty pages triggers break
    assert pages_fetched == [1, 2, 3, 4]
