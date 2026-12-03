import logging
from typing import Generator, Dict, Any, Optional, Set, Callable
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.ybox import YboxParser
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter

logger = logging.getLogger(__name__)


class YboxCrawler(BaseCrawler):
    """Crawler for Ybox student & young professional job platform."""

    source = "ybox"
    community_id = "5a4542f355ae5009afa5a3ec"  # Tuyển dụng community ID

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = YboxParser()

    def get_job_urls(
        self,
        max_pages: Optional[int] = None,
        start_page: int = 1,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
    ) -> Generator[Dict[str, Any], None, None]:
        seen = set()
        page = start_page
        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("[Ybox] Reached max_pages (%d).", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Ybox] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break
            self.current_page = page
            if on_page_start:
                on_page_start(page)
            url = f"https://cdn-api.ybox.vn/post/communityId_{self.community_id}-newest_25-highlight_15-selective_10-page_{page}.json"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[Ybox] Page {page} status {resp.status_code if resp else 'No resp'}")
                break

            try:
                data = resp.json().get("data", {}).get("AllPosts", {})
            except Exception as e:
                logger.error(f"[Ybox] JSON decode error page {page}: {e}")
                break

            found = 0
            # Harvest from Newest, Highlight, and Selective
            for group in ["NewestPosts", "HighlightPosts", "SelectivePosts"]:
                edges = data.get(group, {}).get("edges", [])
                for edge in edges:
                    pid = edge.get("_id")
                    if pid and pid not in seen:
                        seen.add(pid)
                        found += 1
                        yield edge

            if found == 0:
                break
            page += 1
            self.sleep()

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        start_page: int = 1,
        max_age_days: int = 30,
        close_within_days: Optional[int] = None,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        count = 0
        for edge in self.get_job_urls(
            max_pages=max_pages,
            start_page=start_page,
            on_page_start=on_page_start,
            max_safety_pages=max_safety_pages,
        ):
            if limit and count >= limit:
                break

            pid = edge.get("_id")
            if pid:
                composite_id = f"ybox:{pid}"
                if self.redis_dedup and self.redis_dedup.is_seen(composite_id):
                    continue
                if existing_ids and composite_id in existing_ids:
                    continue

            self.sleep()
            detail_url = f"https://ybox.vn/tuyen-dung/{pid}"
            det_resp = self.fetch(detail_url)
            job = None
            if det_resp and det_resp.status_code == 200:
                job = self.parser.parse(det_resp.text, url=detail_url)

            # Fallback to edge data if detail failed
            if not job:
                job = self.parser.parse(edge, url=detail_url)

            if job:
                is_active, reason = JobFreshnessFilter.is_active(
                    job, max_age_days=max_age_days, close_within_days=close_within_days
                )
                if not is_active:
                    logger.debug(f"[FRESHNESS DROP] Skipping {job.id} ({job.title}): {reason}")
                    continue
                if self.redis_dedup and not self.redis_dedup.add_id(job.id):
                    continue
                count += 1
                yield job
