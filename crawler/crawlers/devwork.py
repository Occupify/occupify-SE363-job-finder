import logging
import urllib.parse
from typing import Any, Callable, Generator, Optional, Set

from bs4 import BeautifulSoup

from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.freshness import JobFreshnessFilter
from crawler.models.job import JobPosting
from crawler.parsers.devwork import DevworkParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class DevworkCrawler(BaseCrawler):
    """Crawler for Devwork.vn IT job listings."""

    source = "devwork"
    BASE_URL = "https://devwork.vn"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs: Any):
        kwargs.setdefault("domain_name", "devwork")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = DevworkParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

    def _build_page_url(self, page: int, query: Optional[str] = None) -> str:
        # Always include page= query param; bare /viec-lam returns HTTP 500 on devwork.vn
        if query:
            q_enc = urllib.parse.quote_plus(query)
            return f"{self.BASE_URL}/viec-lam?keyword={q_enc}&page={page}"
        return f"{self.BASE_URL}/viec-lam?page={page}"

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        start_page: int = 1,
        max_age_days: int = 30,
        close_within_days: Optional[int] = None,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
        **kwargs: Any,
    ) -> Generator[JobPosting, None, None]:
        page = start_page
        total_yielded = 0
        seen_ids: Set[str] = set()

        logger.info(
            "Starting Devwork crawl: query='%s', start_page=%d, limit=%s, max_pages=%s",
            query or "",
            start_page,
            limit,
            max_pages,
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("Reached max pages (%d) for Devwork.", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Devwork] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            url = self._build_page_url(page, query=query)
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.error("Failed to fetch Devwork page %d (%s)", page, url)
                break

            soup = BeautifulSoup(resp.text, "lxml")
            items = soup.select("div.listing")
            if not items:
                logger.info("No job items found on Devwork page %d. Ending crawl.", page)
                break

            logger.info("Found %d job cards on Devwork page %d", len(items), page)

            new_items_on_page = 0
            for item in items:
                try:
                    posting = self.parser.parse(item)
                except Exception as exc:
                    logger.warning("Failed to parse Devwork card on page %d: %s", page, exc)
                    continue

                if not posting:
                    continue

                if posting.id in seen_ids:
                    continue
                seen_ids.add(posting.id)
                new_items_on_page += 1

                if self.redis_dedup.is_seen(posting.id):
                    continue
                if existing_ids and posting.id in existing_ids:
                    continue

                is_active, _reason = JobFreshnessFilter.is_active(
                    posting,
                    max_age_days=max_age_days,
                    close_within_days=close_within_days,
                )
                if not is_active:
                    continue

                if not self.redis_dedup.add_id(posting.id):
                    continue

                yield posting
                total_yielded += 1

                if limit is not None and total_yielded >= limit:
                    logger.info("Reached limit (%d) for Devwork.", limit)
                    return

            if new_items_on_page == 0:
                logger.info("No new job items found on Devwork page %d. Ending crawl.", page)
                break

            page += 1
            self.sleep()
