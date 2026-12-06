import logging
import urllib.parse
from typing import Any, Callable, Generator, Optional, Set

from bs4 import BeautifulSoup

from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.freshness import JobFreshnessFilter
from crawler.models.job import JobPosting
from crawler.parsers.joboko import JobokoParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class JobokoCrawler(BaseCrawler):
    """Crawler for Joboko (vn.joboko.com) Vietnam IT job listings."""

    source = "joboko"
    BASE_URL = "https://vn.joboko.com"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs: Any):
        kwargs.setdefault("domain_name", "joboko")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = JobokoParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

    def _build_page_url(self, page: int, query: Optional[str] = None) -> str:
        q_val = (query or "IT").strip() or "IT"
        q_enc = urllib.parse.quote_plus(q_val)
        return f"{self.BASE_URL}/jobs?q={q_enc}&p={page}"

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
            "Starting Joboko crawl: query='%s', start_page=%d, limit=%s, max_pages=%s",
            query or "IT",
            start_page,
            limit,
            max_pages,
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("Reached max pages (%d) for Joboko.", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Joboko] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            url = self._build_page_url(page, query=query)
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.error("Failed to fetch Joboko page %d (%s)", page, url)
                break

            soup = BeautifulSoup(resp.text, "lxml")
            items = soup.select("div.nw-job-list__list > div.item")
            if not items:
                items = soup.select("div.item[data-jid]")
            if not items:
                logger.info("No job items found on Joboko page %d. Ending crawl.", page)
                break

            logger.info("Found %d job cards on Joboko page %d", len(items), page)

            new_items_on_page = 0
            for item in items:
                try:
                    posting = self.parser.parse(item)
                except Exception as exc:
                    logger.warning("Failed to parse Joboko card on page %d: %s", page, exc)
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
                    logger.info("Reached limit (%d) for Joboko.", limit)
                    return

            if new_items_on_page == 0:
                logger.info("No new job items found on Joboko page %d. Ending crawl.", page)
                break

            page += 1
            self.sleep()
