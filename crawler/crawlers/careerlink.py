import re
import logging
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.careerlink import CareerLinkParser, is_robot_challenge
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class CareerLinkCrawler(BaseCrawler):
    BASE_URL = "https://www.careerlink.vn"
    ALLOWED_HOSTS = {"careerlink.vn", "www.careerlink.vn"}
    # Category 19: CNTT - Phần mềm (Software / IT)
    IT_CATEGORY_PATH = "/viec-lam/cntt-phan-mem/19"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "careerlink")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = CareerLinkParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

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
        consecutive_old_pages = 0
        seen_ids: Set[str] = set()

        logger.info(
            f"Starting CareerLink crawl: query='{query or ''}', start_page={start_page}, "
            f"limit={limit}, max_pages={max_pages}, max_age_days={max_age_days}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for CareerLink.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[CareerLink] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            # Build list URL: Pattern 1 (Category) or Pattern 2 (Keyword query inside Category)
            if query:
                list_url = f"{self.BASE_URL}{self.IT_CATEGORY_PATH}?k={query.strip()}&order=posted_date&sort=desc&page={page}"
            else:
                list_url = f"{self.BASE_URL}{self.IT_CATEGORY_PATH}?order=posted_date&sort=desc&page={page}"

            resp = self.fetch(list_url)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch CareerLink list page {page} ({list_url})")
                break

            if is_robot_challenge(resp.text):
                logger.warning(
                    f"[CareerLink] Robot/CAPTCHA challenge page detected on list page {page} ({list_url}); halting crawl cleanly."
                )
                break

            soup = BeautifulSoup(resp.text, "html.parser")

            # Extract job links
            job_entries = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                m = re.search(r"/tim-viec-lam/([^/]+)/(\d+)", href)
                if m:
                    j_slug, j_id = m.group(1), m.group(2)
                    composite_id = f"careerlink:{j_id}"
                    full_url = f"{self.BASE_URL}{href}" if href.startswith("/") else href
                    # Deduplicate across pages and within this page batch
                    if composite_id not in seen_ids:
                        seen_ids.add(composite_id)
                        job_entries.append((composite_id, j_id, full_url))

            if not job_entries:
                logger.info(f"No job links found on CareerLink page {page}. Ending crawl.")
                break

            logger.info(f"Found {len(job_entries)} postings on CareerLink page {page}")

            page_active_count = 0

            for composite_id, j_id, job_url in job_entries:
                if limit is not None and total_yielded >= limit:
                    logger.info(f"Reached limit ({limit}) on CareerLink.")
                    return

                # 1. Redis pre-check
                if self.redis_dedup.is_seen(composite_id):
                    logger.debug(f"[REDIS SKIP] Job {composite_id} already crawled.")
                    continue

                if existing_ids and composite_id in existing_ids:
                    continue

                if not self.is_allowed_url(job_url, self.ALLOWED_HOSTS):
                    logger.warning(
                        "[CareerLink] Skipping off-origin or non-HTTP(S) detail URL: %s",
                        job_url,
                    )
                    continue

                self.sleep()
                detail_resp = self.fetch(job_url)
                if not detail_resp or detail_resp.status_code != 200:
                    logger.warning(f"Failed to fetch detail for {job_url}")
                    continue

                if is_robot_challenge(detail_resp.text):
                    logger.warning(
                        f"[CareerLink] Robot/CAPTCHA challenge page detected on detail {job_url}; halting crawl cleanly."
                    )
                    return

                try:
                    posting = self.parser.parse(detail_resp.text, url=job_url)
                except Exception as e:
                    logger.warning(f"[CareerLink] Failed to parse detail {job_url}: {e}")
                    continue
                if not posting:
                    continue

                # 2. Freshness & Inactive Check
                is_active, reason = JobFreshnessFilter.is_active(
                    posting, max_age_days=max_age_days, close_within_days=close_within_days
                )
                if not is_active:
                    logger.info(f"[FRESHNESS DROP] Skipping {posting.id} ({posting.title}): {reason}")
                    continue

                # 3. Atomic Redis Commit before storage
                if not self.redis_dedup.add_id(posting.id):
                    logger.debug(f"[REDIS DEDUP] Concurrent duplicate dropped: {posting.id}")
                    continue

                total_yielded += 1
                page_active_count += 1
                yield posting

            # If all jobs on page were outdated/closed, track to avoid endless pagination
            if page_active_count == 0:
                consecutive_old_pages += 1
                if consecutive_old_pages >= 3:
                    logger.info("3 consecutive pages yielded 0 active jobs. Halting pagination.")
                    break
            else:
                consecutive_old_pages = 0

            page += 1
