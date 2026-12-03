import re
import logging
import urllib.parse
from typing import Generator, Optional, Set, Callable
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.topcv import TopCVParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class TopCVCrawler(BaseCrawler):
    BASE_URL = "https://www.topcv.vn"

    # Category code for Information Technology (Công nghệ Thông tin / Phần mềm)
    IT_CATEGORY_CODE = "cr257"

    # Common subcategory branches under cr257
    SUB_BRANCHES = {
        "software-engineering": "cb258",
        "testing-qa": "cb259",
        "ai": "cb260",
        "data-science": "cb261",
        "devops-infra": "cb262",
        "security": "cb263",
        "embedded-iot": "cb264",
        "pm-brse": "cb265",
        "architecture": "cb266",
        "ui-ux": "cb267",
        "product-management": "cb268",
        "game-dev": "cb269",
    }

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        # Default impersonate chrome124 to pass Cloudflare challenge
        kwargs.setdefault("impersonate", "chrome124")
        kwargs.setdefault("domain_name", "topcv")
        super().__init__(redis_dedup=redis_dedup, **kwargs)
        self.parser = TopCVParser()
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

        logger.info(
            f"Starting TopCV crawl: domain='{domain}', sub_branch='{sub_branch}', start_page={start_page}, "
            f"query='{query or ''}', limit={limit}, max_pages={max_pages}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for TopCV.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[TopCV] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            # Construct category tree listing URL
            if domain == "software":
                branch_code = self.SUB_BRANCHES.get(sub_branch, sub_branch) if sub_branch else None
                if branch_code:
                    path = f"tim-viec-lam-{self.IT_CATEGORY_CODE}{branch_code}"
                else:
                    path = f"tim-viec-lam-cong-nghe-thong-tin-{self.IT_CATEGORY_CODE}"

                list_url = f"{self.BASE_URL}/{path}?sort=new&page={page}"
                if query:
                    encoded_q = urllib.parse.quote(query)
                    list_url += f"&keyword={encoded_q}"
            else:
                if query:
                    encoded_q = urllib.parse.quote(query)
                    list_url = f"{self.BASE_URL}/tim-viec-lam?keyword={encoded_q}&page={page}"
                else:
                    list_url = f"{self.BASE_URL}/tim-viec-lam-moi-nhat?page={page}"

            resp = self.fetch(list_url)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch TopCV list page {page} ({list_url})")
                break

            soup = BeautifulSoup(resp.text, "html.parser")

            # Extract job detail URLs
            job_links: list[str] = []
            anchor_tags = soup.find_all(
                "a",
                href=re.compile(r"https://www\.topcv\.vn/viec-lam/[a-zA-Z0-9_-]+/\d+\.html"),
            )
            for a in anchor_tags:
                href = a["href"].split("?")[0]
                if href not in seen_urls:
                    seen_urls.add(href)
                    job_links.append(href)

            if not job_links:
                logger.info(f"No job links found on TopCV page {page}.")
                break

            logger.info(f"Found {len(job_links)} jobs on TopCV page {page}")

            for job_url in job_links:
                # Pre-check ID from URL before making detail request
                id_match = re.search(r"/(\d+)\.html", job_url)
                if id_match:
                    job_id = id_match.group(1)
                    composite_id = f"topcv:{job_id}"
                    if self.redis_dedup.is_seen(composite_id):
                        logger.debug(f"[REDIS SKIP] Job {composite_id} already crawled.")
                        continue
                    if existing_ids and composite_id in existing_ids:
                        logger.debug(f"Skipping already stored TopCV job {composite_id}")
                        continue

                self.sleep()
                detail_resp = self.fetch(job_url)
                if not detail_resp or detail_resp.status_code != 200:
                    logger.warning(f"Failed to fetch TopCV detail page: {job_url}")
                    continue

                job = self.parser.parse(detail_resp.text, url=job_url)
                if job:
                    is_active, reason = JobFreshnessFilter.is_active(
                        job, max_age_days=max_age_days, close_within_days=close_within_days
                    )
                    if not is_active:
                        logger.debug(f"[FRESHNESS DROP] Skipping {job.id} ({job.title}): {reason}")
                        continue
                    if not self.redis_dedup.add_id(job.id):
                        continue
                    yield job
                    total_yielded += 1
                    if limit is not None and total_yielded >= limit:
                        logger.info(f"Reached limit ({limit}) for TopCV.")
                        return

            page += 1
            self.sleep()
