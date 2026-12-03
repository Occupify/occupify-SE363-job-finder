import logging
import re
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.vieclam24h import Vieclam24hParser
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter

logger = logging.getLogger(__name__)


class Vieclam24hCrawler(BaseCrawler):
    """Crawler for Vieclam24h recruitment portal."""

    source = "vieclam24h"
    base_url = "https://vieclam24h.vn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = Vieclam24hParser()

    def get_job_urls(
        self,
        max_pages: Optional[int] = None,
        start_page: int = 1,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
    ) -> Generator[str, None, None]:
        seen = set()
        page = start_page
        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("[Vieclam24h] Reached max_pages (%d).", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Vieclam24h] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break
            self.current_page = page
            if on_page_start:
                on_page_start(page)
            url = f"{self.base_url}/tim-kiem-viec-lam-nhanh?q=developer&page={page}"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[Vieclam24h] Page {page} status {resp.status_code if resp else 'No resp'}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            found = 0
            for a in soup.find_all("a", href=True):
                href = a.get("href")
                if "id" in href and href.endswith(".html") and not href.startswith("http"):
                    clean_path = href.split("?")[0]
                    full_url = f"{self.base_url}{clean_path}"
                    if full_url not in seen:
                        seen.add(full_url)
                        found += 1
                        yield full_url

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
        for url in self.get_job_urls(
            max_pages=max_pages,
            start_page=start_page,
            on_page_start=on_page_start,
            max_safety_pages=max_safety_pages,
        ):
            if limit and count >= limit:
                break

            m = re.search(r"id(\d+)\.html", url)
            if m:
                composite_id = f"vieclam24h:{m.group(1)}"
                if self.redis_dedup and self.redis_dedup.is_seen(composite_id):
                    continue
                if existing_ids and composite_id in existing_ids:
                    continue

            self.sleep()
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                continue

            job = self.parser.parse(resp.text, url=url)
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
