import json
import logging
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.glints import GlintsParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class GlintsCrawler(BaseCrawler):
    BASE_URL = "https://glints.com/vn/opportunities/jobs/explore"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "glints")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = GlintsParser()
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
        seen_ids: Set[str] = set()

        logger.info(
            f"Starting Glints crawl: query='{query or ''}', start_page={start_page}, "
            f"limit={limit}, max_pages={max_pages}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for Glints.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Glints] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            # Build URL with category or keyword query
            if query:
                url = f"{self.BASE_URL}?keyword={query.strip()}&country=VN&page={page}"
            else:
                url = f"{self.BASE_URL}?category=Software+Engineering&country=VN&page={page}"

            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch Glints page {page} ({url})")
                break

            # Extract Next.js __NEXT_DATA__
            soup = BeautifulSoup(resp.text, "lxml")
            script_tag = soup.find("script", id="__NEXT_DATA__")
            if not script_tag or not script_tag.string:
                logger.warning(f"No __NEXT_DATA__ found on Glints page {page}")
                break

            try:
                page_data = json.loads(script_tag.string)
                props = page_data.get("props", {}).get("pageProps", {})
                initial_jobs = props.get("initialJobs", {})
                jobs_in_page = initial_jobs.get("jobsInPage", [])
            except Exception as e:
                logger.error(f"Failed to parse Glints JSON on page {page}: {e}")
                break

            if not jobs_in_page:
                logger.info(f"No jobs found on Glints page {page}. Ending crawl.")
                break

            logger.info(f"Found {len(jobs_in_page)} jobs on Glints page {page}")

            new_items_on_page = 0
            for raw_job in jobs_in_page:
                if not isinstance(raw_job, dict):
                    continue
                j_id = raw_job.get("id")
                if not j_id:
                    continue

                composite_id = f"glints:{j_id}"
                if composite_id in seen_ids:
                    continue
                seen_ids.add(composite_id)
                new_items_on_page += 1

                if self.redis_dedup.is_seen(composite_id):
                    continue
                if existing_ids and composite_id in existing_ids:
                    continue

                try:
                    posting = self.parser.parse(raw_job)
                except Exception as e:
                    logger.warning(f"[Glints] Failed to parse job {composite_id} on page {page}: {e}")
                    continue
                if not posting:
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
                    logger.info(f"Reached limit ({limit}) for Glints.")
                    return

            if new_items_on_page == 0:
                logger.info(f"No new jobs found on Glints page {page}. Ending crawl.")
                break

            page += 1
            self.sleep()
