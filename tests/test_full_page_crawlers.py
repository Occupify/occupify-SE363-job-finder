import inspect
import json
import signal
import sys
from types import ModuleType, SimpleNamespace
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from crawler.crawlers import (
    CareerLinkCrawler,
    CareerVietCrawler,
    GlintsCrawler,
    ITviecCrawler,
    IndeedCrawler,
    JobsGOCrawler,
    OneTwoThreeJobCrawler,
    TimViec365Crawler,
    TopCVCrawler,
    TopDevCrawler,
    Vieclam24hCrawler,
    VietnamWorksCrawler,
    YboxCrawler,
)
from crawler.models.job import JobPosting


ALL_13_CRAWLERS = [
    VietnamWorksCrawler,
    ITviecCrawler,
    CareerLinkCrawler,
    TimViec365Crawler,
    IndeedCrawler,
    TopCVCrawler,
    TopDevCrawler,
    GlintsCrawler,
    CareerVietCrawler,
    JobsGOCrawler,
    Vieclam24hCrawler,
    OneTwoThreeJobCrawler,
    YboxCrawler,
]


def _make_resp(status_code: int = 200, text: str = "", json_data=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


class _InMemoryDedup:
    is_connected = False

    def __init__(self):
        self._seen = set()

    def is_seen(self, job_id: str) -> bool:
        return job_id in self._seen

    def add_id(self, job_id: str) -> bool:
        if job_id in self._seen:
            return False
        self._seen.add(job_id)
        return True


# ---------------------------------------------------------------------------
# Config & Workflow Removal Verification
# ---------------------------------------------------------------------------


def test_crawler_config_constants_exist():
    from crawler import config

    assert hasattr(config, "DEFAULT_MAX_SAFETY_PAGES")
    assert hasattr(config, "EXPIRED_RETENTION_DAYS")
    assert hasattr(config, "CRAWLER_SCHEDULE_TIME")
    assert isinstance(config.DEFAULT_MAX_SAFETY_PAGES, int)
    assert config.DEFAULT_MAX_SAFETY_PAGES > 0
    assert isinstance(config.EXPIRED_RETENTION_DAYS, int)
    assert config.EXPIRED_RETENTION_DAYS > 0
    assert isinstance(config.CRAWLER_SCHEDULE_TIME, str)


def test_daily_crawler_github_workflow_deleted():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / ".github" / "workflows" / "daily-crawler.yml").exists()


# ---------------------------------------------------------------------------
# T1-02: Full-Page Crawling Beyond 5 Pages (job123, jobsgo, topdev, vieclam24h, ybox)
# ---------------------------------------------------------------------------


def test_job123_crawls_beyond_5_pages_and_stops_on_empty_or_duplicate(monkeypatch):
    crawler = OneTwoThreeJobCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    pages_seen = []

    def fake_fetch(url, **kwargs):
        page = int(url.split("page=")[1])
        pages_seen.append(page)
        if page <= 8:
            return _make_resp(200, text=f'<a href="https://123job.vn/viec-lam/dev-job-{page}">Job {page}</a>')
        return _make_resp(200, text="<div>No more jobs</div>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    urls = list(crawler.get_job_urls(max_pages=None))
    assert len(urls) == 8
    assert pages_seen == list(range(1, 10))

    # Duplicate-only page terminates immediately
    dup_pages = []

    def fake_fetch_dup(url, **kwargs):
        page = int(url.split("page=")[1])
        dup_pages.append(page)
        return _make_resp(200, text='<a href="https://123job.vn/viec-lam/same-job-1">Same</a>')

    monkeypatch.setattr(crawler, "fetch", fake_fetch_dup)
    dup_urls = list(crawler.get_job_urls(max_pages=None))
    assert dup_urls == ["https://123job.vn/viec-lam/same-job-1"]
    assert dup_pages == [1, 2]


def test_jobsgo_crawls_beyond_5_pages_and_stops_on_empty_or_duplicate(monkeypatch):
    crawler = JobsGOCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    pages_seen = []

    def fake_fetch(url, **kwargs):
        page = int(url.split("page=")[1])
        pages_seen.append(page)
        if page <= 8:
            return _make_resp(200, text=f'<a href="/viec-lam/python-dev-{page}.html">Job {page}</a>')
        return _make_resp(200, text="<div>Empty</div>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    urls = list(crawler.get_job_urls(max_pages=None))
    assert len(urls) == 8
    assert pages_seen == list(range(1, 10))


def test_topdev_crawls_beyond_5_pages_and_deduplicates_repeated_pages(monkeypatch):
    crawler = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    pages_seen = []

    def fake_fetch(url, **kwargs):
        page = int(url.split("page=")[1].split("&")[0])
        pages_seen.append(page)
        if page <= 8:
            return _make_resp(200, json_data={"data": [{"id": 100 + page, "title": f"Dev {page}"}]})
        # Page 9 repeats page 8 item — must stop because 0 unseen items!
        return _make_resp(200, json_data={"data": [{"id": 108, "title": "Dev 8"}]})

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    items = list(crawler.get_job_urls(max_pages=None))
    assert len(items) == 8
    assert [it["id"] for it in items] == [101, 102, 103, 104, 105, 106, 107, 108]
    assert pages_seen == list(range(1, 10))


def test_vieclam24h_crawls_beyond_5_pages_and_stops_on_empty(monkeypatch):
    crawler = Vieclam24hCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    pages_seen = []

    def fake_fetch(url, **kwargs):
        page = int(url.split("page=")[1])
        pages_seen.append(page)
        if page <= 8:
            return _make_resp(200, text=f'<a href="/it/dev-id{1000 + page}.html">Job {page}</a>')
        return _make_resp(200, text="<div>No results</div>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    urls = list(crawler.get_job_urls(max_pages=None))
    assert len(urls) == 8
    assert pages_seen == list(range(1, 10))


def test_ybox_crawls_beyond_5_pages_and_stops_on_empty(monkeypatch):
    crawler = YboxCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    pages_seen = []

    def fake_fetch(url, **kwargs):
        page = int(url.split("page_")[1].split(".json")[0])
        pages_seen.append(page)
        if page <= 8:
            payload = {
                "data": {
                    "AllPosts": {
                        "NewestPosts": {"edges": [{"_id": f"yb_{page}", "title": f"Job {page}"}]},
                        "HighlightPosts": {"edges": []},
                        "SelectivePosts": {"edges": []},
                    }
                }
            }
            return _make_resp(200, json_data=payload)
        payload = {
            "data": {
                "AllPosts": {
                    "NewestPosts": {"edges": []},
                    "HighlightPosts": {"edges": []},
                    "SelectivePosts": {"edges": []},
                }
            }
        }
        return _make_resp(200, json_data=payload)

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    edges = list(crawler.get_job_urls(max_pages=None))
    assert len(edges) == 8
    assert pages_seen == list(range(1, 10))


# ---------------------------------------------------------------------------
# T1-02: Indeed Multi-Page &start=0, 10, 20... Pagination
# ---------------------------------------------------------------------------


def test_indeed_paginates_start_offsets_per_keyword(monkeypatch):
    dedup = _InMemoryDedup()
    crawler = IndeedCrawler(redis_dedup=dedup, delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    now = datetime.now(timezone.utc)
    exp_15d = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    search_urls_called = []

    def fake_fetch(url, **kwargs):
        if "&vjk=" in url:
            jk = url.split("&vjk=")[1]
            return _make_resp(200, text=f"<html><body>Detail {jk}</body></html>")
        search_urls_called.append(url)
        assert "&start=" in url, f"Indeed search URL must include &start= pagination: {url}"
        offset = int(url.split("&start=")[1].split("&")[0])
        if offset in (0, 10, 20):
            jk = f"jk_{offset}"
            return _make_resp(200, text=f'<a data-jk="{jk}" href="/rc/clk?jk={jk}">Job</a>')
        return _make_resp(200, text="<div>No more jobs</div>")

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    monkeypatch.setattr(
        crawler.parser,
        "parse",
        lambda html, url="": JobPosting(
            id=f"indeed:{url.split('vjk=')[1]}",
            source="indeed",
            original_id=url.split("vjk=")[1],
            url=url,
            title=f"Python Dev {url.split('vjk=')[1]}",
            company_name="Indeed Co",
            expired_date=exp_15d,
        ),
    )

    jobs = list(crawler.crawl(query="python", max_pages=None))
    assert [j.original_id for j in jobs] == ["jk_0", "jk_10", "jk_20"]
    assert any("&start=0" in u for u in search_urls_called)
    assert any("&start=10" in u for u in search_urls_called)
    assert any("&start=20" in u for u in search_urls_called)
    assert any("&start=30" in u for u in search_urls_called)


# ---------------------------------------------------------------------------
# T1-03: Worst Case — Infinite Loop Halts at max_safety_pages & Non-200 Stops Cleanly
# ---------------------------------------------------------------------------


def test_five_crawlers_halt_at_max_safety_pages_on_infinite_loop(monkeypatch):
    # 123job
    c1 = OneTwoThreeJobCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(c1, "sleep", lambda: None)
    c1_calls = 0

    def c1_fetch(url, **kw):
        nonlocal c1_calls
        c1_calls += 1
        return _make_resp(200, text=f'<a href="https://123job.vn/viec-lam/inf-{c1_calls}">J</a>')

    monkeypatch.setattr(c1, "fetch", c1_fetch)
    assert len(list(c1.get_job_urls(max_pages=None, max_safety_pages=10))) == 10
    assert c1_calls == 10

    # JobsGO
    c2 = JobsGOCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(c2, "sleep", lambda: None)
    c2_calls = 0

    def c2_fetch(url, **kw):
        nonlocal c2_calls
        c2_calls += 1
        return _make_resp(200, text=f'<a href="/viec-lam/inf-{c2_calls}.html">J</a>')

    monkeypatch.setattr(c2, "fetch", c2_fetch)
    assert len(list(c2.get_job_urls(max_pages=None, max_safety_pages=10))) == 10
    assert c2_calls == 10

    # TopDev
    c3 = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(c3, "sleep", lambda: None)
    c3_calls = 0

    def c3_fetch(url, **kw):
        nonlocal c3_calls
        c3_calls += 1
        return _make_resp(200, json_data={"data": [{"id": c3_calls, "title": "Inf"}]})

    monkeypatch.setattr(c3, "fetch", c3_fetch)
    assert len(list(c3.get_job_urls(max_pages=None, max_safety_pages=10))) == 10
    assert c3_calls == 10

    # Vieclam24h
    c4 = Vieclam24hCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(c4, "sleep", lambda: None)
    c4_calls = 0

    def c4_fetch(url, **kw):
        nonlocal c4_calls
        c4_calls += 1
        return _make_resp(200, text=f'<a href="/it/inf-id{c4_calls}.html">J</a>')

    monkeypatch.setattr(c4, "fetch", c4_fetch)
    assert len(list(c4.get_job_urls(max_pages=None, max_safety_pages=10))) == 10
    assert c4_calls == 10

    # Ybox
    c5 = YboxCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(c5, "sleep", lambda: None)
    c5_calls = 0

    def c5_fetch(url, **kw):
        nonlocal c5_calls
        c5_calls += 1
        return _make_resp(
            200,
            json_data={
                "data": {
                    "AllPosts": {
                        "NewestPosts": {"edges": [{"_id": f"inf_{c5_calls}"}]},
                        "HighlightPosts": {"edges": []},
                        "SelectivePosts": {"edges": []},
                    }
                }
            },
        )

    monkeypatch.setattr(c5, "fetch", c5_fetch)
    assert len(list(c5.get_job_urls(max_pages=None, max_safety_pages=10))) == 10
    assert c5_calls == 10


def test_remaining_crawlers_enforce_max_safety_pages_on_infinite_loop(monkeypatch):
    now = datetime.now(timezone.utc)
    exp_15d = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # VietnamWorks (start_page=0)
    vw = VietnamWorksCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(vw, "sleep", lambda: None)
    vw_pages = []

    def vw_fetch(url, method="POST", json_data=None, **kw):
        p = json_data["page"]
        vw_pages.append(p)
        return _make_resp(200, json_data={"data": [{"jobId": 1000 + p, "jobTitle": f"VW {p}"}]})

    monkeypatch.setattr(vw, "fetch", vw_fetch)
    monkeypatch.setattr(
        vw.parser,
        "parse",
        lambda raw: JobPosting(
            id=f"vietnamworks:{raw['jobId']}",
            source="vietnamworks",
            original_id=str(raw["jobId"]),
            url="https://vw.com/j",
            title=raw["jobTitle"],
            company_name="VW",
            expired_date=exp_15d,
        ),
    )
    vw_jobs = list(vw.crawl(max_pages=None, max_safety_pages=6))
    assert len(vw_jobs) == 6
    assert vw_pages == [0, 1, 2, 3, 4, 5]

    # Indeed
    ind = IndeedCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(ind, "sleep", lambda: None)
    ind_search_calls = 0

    def ind_fetch(url, **kw):
        nonlocal ind_search_calls
        if "&vjk=" in url:
            return _make_resp(200, text="<html>detail</html>")
        ind_search_calls += 1
        return _make_resp(200, text=f'<a data-jk="inf{ind_search_calls}">J</a>')

    monkeypatch.setattr(ind, "fetch", ind_fetch)
    monkeypatch.setattr(
        ind.parser,
        "parse",
        lambda html, url="": JobPosting(
            id=f"indeed:{url.split('vjk=')[1]}",
            source="indeed",
            original_id=url.split("vjk=")[1],
            url=url,
            title="Dev",
            company_name="Co",
            expired_date=exp_15d,
        ),
    )
    ind_jobs = list(ind.crawl(query="python", max_pages=None, max_safety_pages=5))
    assert len(ind_jobs) == 5
    assert ind_search_calls == 5

    # CareerLink, CareerViet, Glints, ITviec, TimViec365, TopCV — verify safety cap on page loop
    # Test Glints (JSON in __NEXT_DATA__)
    gl = GlintsCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(gl, "sleep", lambda: None)
    gl_calls = 0

    def gl_fetch(url, **kw):
        nonlocal gl_calls
        gl_calls += 1
        payload = {"props": {"pageProps": {"initialJobs": {"jobsInPage": [{"id": f"g{gl_calls}"}]}}}}
        return _make_resp(200, text=f'<script id="__NEXT_DATA__">{json.dumps(payload)}</script>')

    monkeypatch.setattr(gl, "fetch", gl_fetch)
    monkeypatch.setattr(
        gl.parser,
        "parse",
        lambda raw: JobPosting(
            id=f"glints:{raw['id']}",
            source="glints",
            original_id=raw["id"],
            url="https://glints.com/j",
            title="Dev",
            company_name="Co",
            expired_date=exp_15d,
        ),
    )
    gl_jobs = list(gl.crawl(max_pages=None, max_safety_pages=7))
    assert len(gl_jobs) == 7
    assert gl_calls == 7

    # CareerViet
    cv = CareerVietCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(cv, "sleep", lambda: None)
    cv_calls = 0

    def cv_fetch(url, **kw):
        nonlocal cv_calls
        cv_calls += 1
        return _make_resp(200, text=f'<div class="job-item" data-id="{cv_calls}">J</div>')

    monkeypatch.setattr(cv, "fetch", cv_fetch)
    monkeypatch.setattr(
        cv.parser,
        "parse",
        lambda item: JobPosting(
            id=f"careerviet:{item['data-id']}",
            source="careerviet",
            original_id=item["data-id"],
            url="https://careerviet.vn/j",
            title="Dev",
            company_name="Co",
            expired_date=exp_15d,
        ),
    )
    cv_jobs = list(cv.crawl(max_pages=None, max_safety_pages=7))
    assert len(cv_jobs) == 7
    assert cv_calls == 7

    # CareerLink, ITviec, TimViec365, TopCV
    html_crawlers = [
        (
            CareerLinkCrawler,
            "careerlink",
            lambda p: f'<a href="/tim-viec-lam/python-dev/{100 + p}">J</a>',
            lambda p: f"careerlink:{100 + p}",
        ),
        (
            ITviecCrawler,
            "itviec",
            lambda p: f'<h3 data-url="https://itviec.com/it-jobs/dev-{1000 + p}">J</h3>',
            lambda p: f"itviec:{1000 + p}",
        ),
        (
            TimViec365Crawler,
            "timviec365",
            lambda p: f'<a href="/dev-p{2000 + p}.html">J</a>',
            lambda p: f"timviec365:{2000 + p}",
        ),
        (
            TopCVCrawler,
            "topcv",
            lambda p: f'<a href="https://www.topcv.vn/viec-lam/dev/{3000 + p}.html">J</a>',
            lambda p: f"topcv:{3000 + p}",
        ),
    ]
    for cls, src_name, make_list_html, make_id in html_crawlers:
        c = cls(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(c, "sleep", lambda: None)
        list_calls = 0

        def _make_fetch(mlh):
            def _f(url, **kw):
                nonlocal list_calls
                if "page=" in url:
                    list_calls += 1
                    return _make_resp(200, text=mlh(list_calls))
                return _make_resp(200, text="<html>detail</html>")

            return _f

        monkeypatch.setattr(c, "fetch", _make_fetch(make_list_html))
        monkeypatch.setattr(
            c.parser,
            "parse",
            lambda html, url="", _mi=make_id, _src=src_name: JobPosting(
                id=_mi(list_calls),
                source=_src,
                original_id=str(list_calls),
                url=url,
                title="Dev",
                company_name="Co",
                expired_date=exp_15d,
            ),
        )
        jobs = list(c.crawl(max_pages=None, max_safety_pages=6))
        assert len(jobs) == 6, f"{cls.__name__} failed max_safety_pages cap"
        assert list_calls == 6


def test_http_403_mid_pagination_stops_cleanly(monkeypatch):
    crawler = OneTwoThreeJobCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(crawler, "sleep", lambda: None)

    def fake_fetch(url, **kw):
        page = int(url.split("page=")[1])
        if page <= 2:
            return _make_resp(200, text=f'<a href="https://123job.vn/viec-lam/ok-{page}">J</a>')
        return _make_resp(403, text="Forbidden")

    monkeypatch.setattr(crawler, "fetch", fake_fetch)
    urls = list(crawler.get_job_urls(max_pages=None))
    assert len(urls) == 2


# ---------------------------------------------------------------------------
# T1-02: All 13 Crawlers Default close_within_days=None & Accept 15-day Active Jobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("crawler_cls", ALL_13_CRAWLERS)
def test_all_13_crawlers_signature_defaults_close_within_days_none_and_has_safety_cap(crawler_cls):
    sig = inspect.signature(crawler_cls.crawl)
    assert "close_within_days" in sig.parameters, f"{crawler_cls.__name__}.crawl missing close_within_days"
    assert sig.parameters["close_within_days"].default is None, (
        f"{crawler_cls.__name__}.crawl close_within_days default should be None, "
        f"got {sig.parameters['close_within_days'].default!r}"
    )
    assert "max_safety_pages" in sig.parameters, f"{crawler_cls.__name__}.crawl missing max_safety_pages"


def test_five_crawlers_accept_15_day_active_job_by_default(monkeypatch):
    now = datetime.now(timezone.utc)
    exp_15d = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # TopDev
    td = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(td, "sleep", lambda: None)
    monkeypatch.setattr(td, "get_job_urls", lambda **kw: iter([{"id": 99, "title": "15d Dev"}]))
    monkeypatch.setattr(td, "fetch", lambda url, **kw: _make_resp(200, json_data={"data": {"id": 99}}))
    monkeypatch.setattr(
        td.parser,
        "parse",
        lambda d, url="": JobPosting(
            id="topdev:99",
            source="topdev",
            original_id="99",
            url=url,
            title="15d Dev",
            company_name="TD",
            expired_date=exp_15d,
        ),
    )
    assert len(list(td.crawl(max_pages=1))) == 1

    # Ybox
    yb = YboxCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(yb, "sleep", lambda: None)
    monkeypatch.setattr(
        yb,
        "get_job_urls",
        lambda **kw: iter([{"_id": "6178c488ab8ac546132b7499", "title": "[HCM] 15d Job", "timeEnd": exp_15d}]),
    )
    monkeypatch.setattr(yb, "fetch", lambda url, **kw: None)
    assert len(list(yb.crawl(max_pages=1))) == 1

    # 123job, JobsGO, Vieclam24h
    html = (
        f'<script type="application/ld+json">{{"@type":"JobPosting","title":"15d Job",'
        f'"hiringOrganization":{{"name":"Co"}},"validThrough":"{exp_15d}"}}</script>'
    )
    for cls, url in [
        (OneTwoThreeJobCrawler, "https://123job.vn/viec-lam/dev-15d"),
        (JobsGOCrawler, "https://jobsgo.vn/viec-lam/dev-1515.html"),
        (Vieclam24hCrawler, "https://vieclam24h.vn/it/dev-id1515.html"),
    ]:
        c = cls(delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(c, "sleep", lambda: None)
        monkeypatch.setattr(c, "get_job_urls", lambda _u=url, **kw: iter([_u]))
        monkeypatch.setattr(c, "fetch", lambda u, **kw: _make_resp(200, text=html))
        jobs = list(c.crawl(max_pages=1))
        assert len(jobs) == 1, f"{cls.__name__} dropped a 15-day active job by default"


# ---------------------------------------------------------------------------
# T1-04: handle_crawl Maintenance, Strict Sequential Order, Exception Isolation, Signal Hygiene
# ---------------------------------------------------------------------------


def _patch_pgvector_storage(monkeypatch, fake_cls):
    """Patch services.storage.pgvector_storage.PgVectorStorage without importing heavy ML deps."""
    mod_name = "services.storage.pgvector_storage"
    if mod_name in sys.modules:
        monkeypatch.setattr(sys.modules[mod_name], "PgVectorStorage", fake_cls)
        return
    if "services" not in sys.modules:
        pkg = ModuleType("services")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "services", pkg)
    if "services.storage" not in sys.modules:
        subpkg = ModuleType("services.storage")
        subpkg.__path__ = []
        monkeypatch.setitem(sys.modules, "services.storage", subpkg)
    fake_mod = ModuleType(mod_name)
    fake_mod.PgVectorStorage = fake_cls
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)


def test_handle_crawl_runs_maintenance_sequential_order_and_isolates_failure(monkeypatch, tmp_path):
    import crawler.run_crawler as rc

    execution_log = []
    saved_batches = []
    maintenance_calls = []

    class FakePgStorage:
        def __init__(self, **kwargs):
            pass

        def count(self):
            return 0

        def count_by_source(self):
            return {}

        def count_by_role(self):
            return {}

        def get_existing_ids(self, source=None):
            return set()

        def mark_expired_jobs(self):
            maintenance_calls.append(("mark_expired_jobs",))
            return 4

        def prune_expired_jobs(self, older_than_days=30):
            maintenance_calls.append(("prune_expired_jobs", older_than_days))
            return 2

        def save_jobs(self, jobs, embed=False, embedder=None):
            saved_batches.append([j.id for j in jobs])

    class FakeDedup:
        is_connected = False

        def __init__(self, **kwargs):
            pass

    def _make_crawler_cls(name: str, should_fail: bool = False):
        class _FakeCrawler:
            last_latency_ms = 2.0
            current_page = 3

            def __init__(self, **kwargs):
                pass

            def crawl(self, **kwargs):
                execution_log.append(f"start:{name}")
                yield JobPosting(
                    id=f"{name}:1",
                    source=name,
                    original_id="1",
                    url=f"https://example.com/{name}/1",
                    title=f"Job {name}",
                    company_name="Co",
                )
                if should_fail:
                    raise RuntimeError(f"Simulated crash in {name}")
                execution_log.append(f"end:{name}")

            def log_success(self, job, elapsed_ms=0.0):
                pass

        return _FakeCrawler

    _patch_pgvector_storage(monkeypatch, FakePgStorage)
    monkeypatch.setattr(rc, "RedisDeduplicator", FakeDedup)

    state_file = tmp_path / "state.json"
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=state_file))

    # Patch all 13 crawler classes: vietnamworks fails after 1 job; itviec & remaining succeed sequentially
    crawler_attr_map = [
        ("VietnamWorksCrawler", "vietnamworks", True),
        ("ITviecCrawler", "itviec", False),
        ("CareerLinkCrawler", "careerlink", False),
        ("TimViec365Crawler", "timviec365", False),
        ("IndeedCrawler", "indeed", False),
        ("TopCVCrawler", "topcv", False),
        ("TopDevCrawler", "topdev", False),
        ("GlintsCrawler", "glints", False),
        ("CareerVietCrawler", "careerviet", False),
        ("JobsGOCrawler", "jobsgo", False),
        ("Vieclam24hCrawler", "vieclam24h", False),
        ("OneTwoThreeJobCrawler", "123job", False),
        ("YboxCrawler", "ybox", False),
    ]
    for attr_name, src_name, fail_flag in crawler_attr_map:
        monkeypatch.setattr(rc, attr_name, _make_crawler_cls(src_name, should_fail=fail_flag))

    sentinel_sigint = lambda sig, frame: None
    prev_sigint = signal.signal(signal.SIGINT, sentinel_sigint)
    try:
        args = SimpleNamespace(
            verbose=False,
            sqlite=None,
            no_embed=True,
            kafka=False,
            kafka_bootstrap="localhost:9092",
            pg_host="localhost",
            pg_port=5432,
            pg_db="crawljd",
            pg_user="crawljd",
            pg_password="secret",
            redis_host="localhost",
            redis_port=6379,
            redis_db=0,
            source="all",
            role=None,
            delay_min=0.0,
            delay_max=0.0,
            resume=False,
            skip_existing=True,
            limit=None,
            max_pages=None,
            max_age_days=30,
            close_within_days=None,
            max_safety_pages=500,
            expired_retention_days=45,
        )
        rc.handle_crawl(args)
        # SIGINT handler must be restored after handle_crawl finishes
        assert signal.getsignal(signal.SIGINT) is sentinel_sigint
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    # 1. Maintenance ran before platforms with configured retention days
    assert maintenance_calls == [("mark_expired_jobs",), ("prune_expired_jobs", 45)]

    # 2. Strict sequential execution: vietnamworks started first and crashed, then itviec..ybox all ran strictly in order
    assert execution_log[0] == "start:vietnamworks"
    assert execution_log[1:3] == ["start:itviec", "end:itviec"]
    assert execution_log[-2:] == ["start:ybox", "end:ybox"]
    # Partial batch from failing vietnamworks was flushed AND subsequent platforms saved
    flattened_saved = [jid for batch in saved_batches for jid in batch]
    assert "vietnamworks:1" in flattened_saved
    assert "itviec:1" in flattened_saved
    assert "ybox:1" in flattened_saved

    # 3. Checkpoint persisted status="failed" for vietnamworks and "completed" for itviec
    state_data = json.loads(state_file.read_text(encoding="utf-8"))
    assert state_data["vietnamworks"]["status"] == "failed"
    assert state_data["itviec"]["status"] == "completed"


def test_run_crawler_cli_defaults_for_crawl_and_schedule(monkeypatch):
    import crawler.run_crawler as rc
    from crawler.config import CRAWLER_SCHEDULE_TIME, DEFAULT_MAX_SAFETY_PAGES, EXPIRED_RETENTION_DAYS

    captured_crawl_args = []
    monkeypatch.setattr(rc, "handle_crawl", lambda args, **kw: captured_crawl_args.append(args))

    # 1. crawl subcommand defaults
    monkeypatch.setattr(sys, "argv", ["run_crawler.py", "crawl"])
    rc.main()
    assert len(captured_crawl_args) == 1
    c_args = captured_crawl_args[0]
    assert c_args.close_within_days is None
    assert c_args.expired_retention_days == EXPIRED_RETENTION_DAYS
    assert c_args.max_safety_pages == DEFAULT_MAX_SAFETY_PAGES

    # 2. schedule subcommand defaults
    captured_sched_init = {}

    class FakeScheduler:
        def __init__(self, crawl_fn, run_time, interval_hours, run_now):
            captured_sched_init.update(
                {"run_time": run_time, "interval_hours": interval_hours, "run_now": run_now}
            )
            self.stop_event = None

        def start(self):
            pass

    import crawler.scheduler as sched_mod

    monkeypatch.setattr(sched_mod, "DailyCrawlerScheduler", FakeScheduler)
    monkeypatch.setattr(sys, "argv", ["run_crawler.py", "schedule"])
    rc.main()
    assert captured_sched_init["run_time"] == CRAWLER_SCHEDULE_TIME


def test_handle_crawl_continues_if_pre_crawl_maintenance_fails(monkeypatch, tmp_path, caplog):
    import crawler.run_crawler as rc

    saved = []

    class FailingMaintenanceStorage:
        def __init__(self, **kwargs):
            pass

        def count(self):
            return 0

        def count_by_source(self):
            return {}

        def count_by_role(self):
            return {}

        def get_existing_ids(self, source=None):
            return set()

        def mark_expired_jobs(self):
            raise RuntimeError("Transient DB lock")

        def prune_expired_jobs(self, older_than_days=30):
            return 0

        def save_jobs(self, jobs, embed=False, embedder=None):
            saved.extend(j.id for j in jobs)

    class FakeCrawler:
        last_latency_ms = 1.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            yield JobPosting(
                id="ybox:77",
                source="ybox",
                original_id="77",
                url="https://ybox.vn/tuyen-dung/77",
                title="Resilient Job",
                company_name="Co",
            )

        def log_success(self, job, elapsed_ms=0.0):
            pass

    class FakeDedup:
        is_connected = False

        def __init__(self, **kwargs):
            pass

    _patch_pgvector_storage(monkeypatch, FailingMaintenanceStorage)
    monkeypatch.setattr(rc, "YboxCrawler", FakeCrawler)
    monkeypatch.setattr(rc, "RedisDeduplicator", FakeDedup)
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=tmp_path / "state.json"))

    args = SimpleNamespace(
        verbose=False,
        sqlite=None,
        no_embed=True,
        kafka=False,
        kafka_bootstrap="localhost:9092",
        pg_host="localhost",
        pg_port=5432,
        pg_db="crawljd",
        pg_user="crawljd",
        pg_password="secret",
        redis_host="localhost",
        redis_port=6379,
        redis_db=0,
        source="ybox",
        role=None,
        delay_min=0.0,
        delay_max=0.0,
        resume=False,
        skip_existing=True,
        limit=1,
        max_pages=1,
        max_age_days=30,
        close_within_days=None,
        max_safety_pages=500,
        expired_retention_days=30,
    )
    with caplog.at_level("WARNING"):
        rc.handle_crawl(args)

    assert saved == ["ybox:77"]
    assert "expired_maintenance_failed" in caplog.text


def test_remaining_crawlers_forward_close_within_days_to_freshness_filter(monkeypatch):
    """Explicit close_within_days=7 filters out a 15-day job, whereas default None keeps it."""
    now = datetime.now(timezone.utc)
    exp_15d = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # VietnamWorks
    for close_days, expected in [(None, 1), (7, 0)]:
        vw = VietnamWorksCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(vw, "sleep", lambda: None)
        monkeypatch.setattr(
            vw,
            "fetch",
            lambda url, **kw: _make_resp(200, json_data={"data": [{"jobId": 501, "jobTitle": "Dev"}]}),
        )
        monkeypatch.setattr(
            vw.parser,
            "parse",
            lambda raw: JobPosting(
                id="vietnamworks:501",
                source="vietnamworks",
                original_id="501",
                url="https://vw.com/501",
                title="Dev",
                company_name="VW",
                expired_date=exp_15d,
            ),
        )
        assert len(list(vw.crawl(max_pages=1, close_within_days=close_days))) == expected

    # Indeed
    for close_days, expected in [(None, 1), (7, 0)]:
        ind = IndeedCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(ind, "sleep", lambda: None)
        monkeypatch.setattr(
            ind,
            "fetch",
            lambda url, **kw: _make_resp(200, text="<html>detail</html>")
            if "&vjk=" in url
            else _make_resp(200, text='<a data-jk="abc123">J</a>'),
        )
        monkeypatch.setattr(
            ind.parser,
            "parse",
            lambda html, url="": JobPosting(
                id="indeed:abc123",
                source="indeed",
                original_id="abc123",
                url=url,
                title="Dev",
                company_name="Co",
                expired_date=exp_15d,
            ),
        )
        assert len(list(ind.crawl(query="python", max_pages=1, close_within_days=close_days))) == expected

    # Glints
    for close_days, expected in [(None, 1), (7, 0)]:
        gl = GlintsCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(gl, "sleep", lambda: None)
        payload = {"props": {"pageProps": {"initialJobs": {"jobsInPage": [{"id": "g1"}]}}}}
        monkeypatch.setattr(
            gl,
            "fetch",
            lambda url, **kw: _make_resp(200, text=f'<script id="__NEXT_DATA__">{json.dumps(payload)}</script>'),
        )
        monkeypatch.setattr(
            gl.parser,
            "parse",
            lambda raw: JobPosting(
                id="glints:g1",
                source="glints",
                original_id="g1",
                url="https://glints.com/g1",
                title="Dev",
                company_name="Co",
                expired_date=exp_15d,
            ),
        )
        assert len(list(gl.crawl(max_pages=1, close_within_days=close_days))) == expected

    # CareerViet
    for close_days, expected in [(None, 1), (7, 0)]:
        cv = CareerVietCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
        monkeypatch.setattr(cv, "sleep", lambda: None)
        monkeypatch.setattr(cv, "fetch", lambda url, **kw: _make_resp(200, text='<div class="job-item">J</div>'))
        monkeypatch.setattr(
            cv.parser,
            "parse",
            lambda item: JobPosting(
                id="careerviet:1",
                source="careerviet",
                original_id="1",
                url="https://careerviet.vn/1",
                title="Dev",
                company_name="Co",
                expired_date=exp_15d,
            ),
        )
        assert len(list(cv.crawl(max_pages=1, close_within_days=close_days))) == expected

    # CareerLink, ITviec, TimViec365, TopCV
    for cls, src_name, list_html in [
        (CareerLinkCrawler, "careerlink", '<a href="/tim-viec-lam/dev/101">J</a>'),
        (ITviecCrawler, "itviec", '<h3 data-url="https://itviec.com/it-jobs/dev-1001">J</h3>'),
        (TimViec365Crawler, "timviec365", '<a href="/dev-p2001.html">J</a>'),
        (TopCVCrawler, "topcv", '<a href="https://www.topcv.vn/viec-lam/dev/3001.html">J</a>'),
    ]:
        for close_days, expected in [(None, 1), (7, 0)]:
            c = cls(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
            monkeypatch.setattr(c, "sleep", lambda: None)
            monkeypatch.setattr(
                c,
                "fetch",
                lambda url, _lh=list_html, **kw: _make_resp(200, text=_lh)
                if "page=" in url
                else _make_resp(200, text="<html>detail</html>"),
            )
            monkeypatch.setattr(
                c.parser,
                "parse",
                lambda html, url="", _s=src_name: JobPosting(
                    id=f"{_s}:1",
                    source=_s,
                    original_id="1",
                    url=url,
                    title="Dev",
                    company_name="Co",
                    expired_date=exp_15d,
                ),
            )
            assert len(list(c.crawl(max_pages=1, close_within_days=close_days))) == expected, (
                f"{cls.__name__} failed close_within_days={close_days}"
            )


def test_topdev_and_indeed_error_and_mosaic_edge_cases(monkeypatch):
    # TopDev: non-200 and JSON decode error break cleanly, max_pages respected
    td = TopDevCrawler(delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(td, "sleep", lambda: None)
    monkeypatch.setattr(td, "fetch", lambda url, **kw: _make_resp(500, text="err"))
    assert list(td.get_job_urls(max_pages=None)) == []

    monkeypatch.setattr(td, "fetch", lambda url, **kw: _make_resp(200, text="not-json"))
    assert list(td.get_job_urls(max_pages=None)) == []

    page_seen = []
    monkeypatch.setattr(
        td,
        "fetch",
        lambda url, **kw: _make_resp(200, json_data={"data": [{"id": int(url.split('page=')[1].split('&')[0])}]}),
    )
    assert len(list(td.get_job_urls(max_pages=2, on_page_start=page_seen.append))) == 2
    assert page_seen == [1, 2]

    # Indeed: mosaic JSON extraction, non-200 termination, max_pages termination
    ind = IndeedCrawler(redis_dedup=_InMemoryDedup(), delay_min=0.0, delay_max=0.0)
    monkeypatch.setattr(ind, "sleep", lambda: None)
    mosaic_json = json.dumps(
        {
            "metaData": {
                "mosaicProviderJobCardsModel": {
                    "results": [
                        {"jobkey": "mk1", "expired": False},
                        {"jobkey": "mk_exp", "expired": True},
                    ]
                }
            }
        }
    )
    mosaic_html = f'<script>window.mosaic.providerData["mosaic-provider-jobcards"]={mosaic_json};</script>'
    now = datetime.now(timezone.utc)
    exp_15d = (now + timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def fake_ind_fetch(url, **kw):
        if "&vjk=" in url:
            return _make_resp(200, text="<html>detail</html>")
        if "&start=0" in url:
            return _make_resp(200, text=mosaic_html)
        return _make_resp(403, text="blocked")

    monkeypatch.setattr(ind, "fetch", fake_ind_fetch)
    monkeypatch.setattr(
        ind.parser,
        "parse",
        lambda html, url="": JobPosting(
            id=f"indeed:{url.split('vjk=')[1]}",
            source="indeed",
            original_id=url.split("vjk=")[1],
            url=url,
            title="Mosaic Dev",
            company_name="Co",
            expired_date=exp_15d,
        ),
    )
    jobs = list(ind.crawl(query="python", max_pages=3, on_page_start=lambda p: None))
    assert [j.original_id for j in jobs] == ["mk1"]
