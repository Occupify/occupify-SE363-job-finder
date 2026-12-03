import re
import logging
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.itviec import ITviecParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class ITviecCrawler(BaseCrawler):
    BASE_URL = "https://itviec.com"

    # Common sub-role branches on ITviec
    SUB_BRANCHES = {
        "software-engineer": "software-engineer",
        "backend": "backend-developer",
        "frontend": "frontend-developer",
        "fullstack": "fullstack-developer",
        "devops": "devops-engineer",
        "data-engineer": "data-engineer",
        "data-analyst": "data-analyst",
        "ai": "ai-engineer",
        "qa-qc": "qa-qc",
        "mobile": "mobile-developer",
        "system-engineer": "system-engineer",
    }

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "itviec")
        super().__init__(**kwargs)
        self.parser = ITviecParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        domain: str = "software",
        sub_branch: Optional[str] = None,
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
        seen_urls: Set[str] = set()
        consecutive_old_pages = 0

        logger.info(
            f"Starting ITviec crawl: domain='{domain}', sub_branch='{sub_branch}', start_page={start_page}, "
            f"query='{query or ''}', limit={limit}, max_pages={max_pages}, max_age_days={max_age_days}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for ITviec.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[ITviec] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            # Build list URL
            branch_slug = self.SUB_BRANCHES.get(sub_branch, sub_branch) if sub_branch else None
            if branch_slug:
                list_url = f"{self.BASE_URL}/it-jobs/{branch_slug}?page={page}"
                if query:
                    list_url += f"&query={query.strip()}"
            elif query:
                search_slug = query.strip().replace(" ", "-").lower()
                list_url = f"{self.BASE_URL}/it-jobs/{search_slug}?page={page}"
            else:
                list_url = f"{self.BASE_URL}/it-jobs?page={page}"

            resp = self.fetch(list_url)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch ITviec list page {page} ({list_url})")
                break

            soup = BeautifulSoup(resp.text, "html.parser")

            # Extract job links
            job_links: list[str] = []
            h3_elements = soup.find_all("h3", attrs={"data-url": True})
            for h3 in h3_elements:
                url = h3.get("data-url", "").split("?")[0]
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    job_links.append(url)

            # Fallback to anchor tags if data-url not found
            if not job_links:
                for a in soup.find_all("a", href=re.compile(r"/it-jobs/[a-zA-Z0-9_-]+-\d{4}")):
                    full_url = a["href"].split("?")[0]
                    if not full_url.startswith("http"):
                        full_url = f"{self.BASE_URL}{full_url}"
                    if full_url not in seen_urls:
                        seen_urls.add(full_url)
                        job_links.append(full_url)

            if not job_links:
                logger.info(f"No job links found on ITviec page {page}.")
                break

            logger.info(f"Found {len(job_links)} jobs on ITviec page {page}")

            page_active_count = 0

            for job_url in job_links:
                if limit is not None and total_yielded >= limit:
                    logger.info(f"Reached limit ({limit}) for ITviec.")
                    return

                # Pre-check ID before making detail request
                composite_id = ""
                id_match = re.search(r"-(\d{3,6})(?:\?|$)", job_url)
                if id_match:
                    job_id = id_match.group(1)
                    composite_id = f"itviec:{job_id}"

                    # 1. Redis pre-check
                    if self.redis_dedup.is_seen(composite_id):
                        logger.debug(f"[REDIS SKIP] Job {composite_id} already crawled.")
                        continue

                    if existing_ids and composite_id in existing_ids:
                        logger.debug(f"Skipping already stored ITviec job {composite_id}")
                        continue

                self.sleep()
                detail_resp = self.fetch(job_url)
                if not detail_resp or detail_resp.status_code != 200:
                    logger.warning(f"Failed to fetch ITviec detail page: {job_url}")
                    continue

                job = self.parser.parse(detail_resp.text, url=job_url)
                if not job:
                    continue

                # 2. Freshness & Inactive Check
                is_active, reason = JobFreshnessFilter.is_active(
                    job, max_age_days=max_age_days, close_within_days=close_within_days
                )
                if not is_active:
                    logger.info(f"[FRESHNESS DROP] Skipping {job.id} ({job.title}): {reason}")
                    continue

                # 3. Atomic Redis Commit
                if not self.redis_dedup.add_id(job.id):
                    logger.debug(f"[REDIS DEDUP] Concurrent duplicate dropped: {job.id}")
                    continue

                total_yielded += 1
                page_active_count += 1
                yield job

            if page_active_count == 0:
                consecutive_old_pages += 1
                if consecutive_old_pages >= 3:
                    logger.info("3 consecutive pages yielded 0 active jobs on ITviec. Stopping.")
                    break
            else:
                consecutive_old_pages = 0

            page += 1
            self.sleep()
