import logging
import urllib.parse
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.careerviet import CareerVietParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class CareerVietCrawler(BaseCrawler):
    BASE_URL = "https://careerviet.vn"
    # Category 26: CNTT - Phần mềm (IT / Software)
    IT_PATH = "/viec-lam/cntt-phan-mem-c26-vi.html"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "careerviet")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = CareerVietParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

    def _build_page_url(self, page: int, query: Optional[str] = None) -> str:
        """Build CareerViet path-based pagination URL (page 1 has no -trang- suffix)."""
        if query:
            q_enc = urllib.parse.quote(query.strip())
            if page <= 1:
                return f"{self.BASE_URL}/viec-lam/{q_enc}-k-vi.html"
            return f"{self.BASE_URL}/viec-lam/{q_enc}-k-trang-{page}-vi.html"
        if page <= 1:
            return f"{self.BASE_URL}{self.IT_PATH}"
        paginated_path = self.IT_PATH.replace("-vi.html", f"-trang-{page}-vi.html")
        return f"{self.BASE_URL}{paginated_path}"

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        domain: str = "software",
        start_page: int = 1,
        max_age_days: int = 30,
        close_within_days: Optional[int] = None,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        page = start_page
        total_yielded = 0
        seen_ids: Set[str] = set()

        logger.info(
            f"Starting CareerViet crawl: query='{query or ''}', start_page={start_page}, "
            f"limit={limit}, max_pages={max_pages}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for CareerViet.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[CareerViet] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            url = self._build_page_url(page=page, query=query)

            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch CareerViet page {page} ({url})")
                break

            soup = BeautifulSoup(resp.text, "lxml")
            items = soup.select("div.job-item")
            if not items:
                logger.info(f"No job items found on CareerViet page {page}. Ending crawl.")
                break

            logger.info(f"Found {len(items)} jobs on CareerViet page {page}")

            new_items_on_page = 0
            for item in items:
                try:
                    posting = self.parser.parse(item)
                except Exception as e:
                    logger.warning(f"[CareerViet] Failed to parse job item on page {page}: {e}")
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

                is_active, reason = JobFreshnessFilter.is_active(
                    posting, max_age_days=max_age_days, close_within_days=close_within_days
                )
                if not is_active:
                    continue

                if not self.redis_dedup.add_id(posting.id):
                    continue

                yield posting
                total_yielded += 1

                if limit is not None and total_yielded >= limit:
                    logger.info(f"Reached limit ({limit}) for CareerViet.")
                    return

            if new_items_on_page == 0:
                logger.info(f"No new job items found on CareerViet page {page}. Ending crawl.")
                break

            page += 1
            self.sleep()
