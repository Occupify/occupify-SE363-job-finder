import logging
import urllib.parse
from typing import Any, Callable, Generator, Optional, Set

from bs4 import BeautifulSoup

from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.freshness import JobFreshnessFilter
from crawler.models.job import JobPosting
from crawler.parsers.aniday import AnidayParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class AnidayCrawler(BaseCrawler):
    """Crawler for Aniday (aniday.com) Vietnam IT job listings."""

    source = "aniday"
    BASE_URL = "https://aniday.com"
    ALLOWED_HOSTS = {"aniday.com", "www.aniday.com"}
    IT_PATH = "/en/job-it-cr1"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs: Any):
        kwargs.setdefault("domain_name", "aniday")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = AnidayParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

    def _build_page_url(self, page: int, query: Optional[str] = None) -> str:
        if query:
            q_enc = urllib.parse.quote_plus(query)
            return f"{self.BASE_URL}/en/job?keyword={q_enc}&page={page}"
        return f"{self.BASE_URL}{self.IT_PATH}?page={page}"

    def _enrich_from_detail(self, card_posting: JobPosting) -> JobPosting:
        """Fetches Aniday job detail page to enrich company, location, description, and dates."""
        if not self.is_allowed_url(card_posting.url, self.ALLOWED_HOSTS):
            logger.warning(
                "[Aniday] Skipping off-origin or non-HTTP(S) detail URL: %s",
                card_posting.url,
            )
            return card_posting
        try:
            self.sleep()
            detail_resp = self.fetch(card_posting.url)
            if not detail_resp or detail_resp.status_code != 200:
                return card_posting
            detailed = self.parser.parse(
                detail_resp.text,
                url=card_posting.url,
                card_skills=card_posting.skills,
                fallback_id=card_posting.original_id,
            )
            if not detailed:
                return card_posting
            # Preserve canonical card ID so dedup keys never drift from committed IDs
            detailed.original_id = card_posting.original_id
            detailed.id = card_posting.id
            # Preserve concrete card salary if detail JSON-LD reported negotiable/0
            if detailed.salary.is_negotiable and not card_posting.salary.is_negotiable:
                detailed.salary = card_posting.salary
            return detailed
        except Exception as exc:
            logger.warning("Failed to enrich Aniday detail %s: %s", card_posting.url, exc)
            return card_posting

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
        fetch_details: bool = True,
        **kwargs: Any,
    ) -> Generator[JobPosting, None, None]:
        page = start_page
        total_yielded = 0
        seen_ids: Set[str] = set()

        logger.info(
            "Starting Aniday crawl: query='%s', start_page=%d, limit=%s, max_pages=%s",
            query or "",
            start_page,
            limit,
            max_pages,
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("Reached max pages (%d) for Aniday.", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Aniday] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            url = self._build_page_url(page, query=query)
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.error("Failed to fetch Aniday page %d (%s)", page, url)
                break

            soup = BeautifulSoup(resp.text, "lxml")
            items = soup.select("div.job-item-card")
            if not items:
                logger.info("No job items found on Aniday page %d. Ending crawl.", page)
                break

            logger.info("Found %d job cards on Aniday page %d", len(items), page)

            new_items_on_page = 0
            for item in items:
                try:
                    posting = self.parser.parse(item)
                except Exception as exc:
                    logger.warning("Failed to parse Aniday card on page %d: %s", page, exc)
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

                if fetch_details:
                    posting = self._enrich_from_detail(posting)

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
                    logger.info("Reached limit (%d) for Aniday.", limit)
                    return

            if new_items_on_page == 0:
                logger.info("No new job items found on Aniday page %d. Ending crawl.", page)
                break

            page += 1
            self.sleep()
