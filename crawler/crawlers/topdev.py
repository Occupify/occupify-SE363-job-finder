import logging
from typing import Generator, Dict, Any, Optional, Set, Callable
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.topdev import TopDevParser
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter

logger = logging.getLogger(__name__)


class TopDevCrawler(BaseCrawler):
    """Crawler for TopDev tech recruitment platform via its direct REST API."""

    source = "topdev"
    base_url = "https://api.topdev.vn/td/v2"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = TopDevParser()

    def get_job_urls(
        self,
        max_pages: Optional[int] = None,
        start_page: int = 1,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
    ) -> Generator[Dict[str, Any], None, None]:
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://topdev.vn/",
            "Origin": "https://topdev.vn",
        }
        seen = set()
        page = start_page
        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("[TopDev] Reached max_pages (%d).", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[TopDev] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break
            self.current_page = page
            if on_page_start:
                on_page_start(page)
            url = f"{self.base_url}/jobs?fields[job]=id,title,salary,company,skills,address&page={page}&page_size=20"
            resp = self.fetch(url, headers=headers)
            if not resp or resp.status_code != 200:
                logger.warning(f"[TopDev] Failed page {page} with status {resp.status_code if resp else 'No resp'}")
                break
            try:
                data = resp.json()
            except Exception as e:
                logger.error(f"[TopDev] Failed to parse JSON response on page {page}: {e}")
                break

            jobs = data.get("data", [])
            if not jobs:
                break

            found = 0
            for item in jobs:
                item_id = item.get("id")
                dedup_key = str(item_id) if item_id is not None else repr(item)
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    found += 1
                    yield item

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
        last_page: Optional[int] = None
        page_new_count = 0
        consecutive_empty_pages = 0
        max_consecutive_empty_pages = 3
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://topdev.vn/",
        }
        for item in self.get_job_urls(
            max_pages=max_pages,
            start_page=start_page,
            on_page_start=on_page_start,
            max_safety_pages=max_safety_pages,
        ):
            if self.current_page != last_page:
                if last_page is not None:
                    if page_new_count == 0:
                        consecutive_empty_pages += 1
                        if consecutive_empty_pages >= max_consecutive_empty_pages:
                            logger.info(
                                "[TopDev] %d consecutive pages yielded 0 new active jobs. Stopping.",
                                max_consecutive_empty_pages,
                            )
                            break
                    else:
                        consecutive_empty_pages = 0
                last_page = self.current_page
                page_new_count = 0

            if limit and count >= limit:
                break
            job_id = item.get("id")
            if not job_id:
                continue

            composite_id = f"topdev:{job_id}"
            if self.redis_dedup and self.redis_dedup.is_seen(composite_id):
                continue
            if existing_ids and composite_id in existing_ids:
                continue

            self.sleep()
            detail_data = {}
            det_url = f"{self.base_url}/jobs/{job_id}"
            det_resp = self.fetch(det_url, headers=headers)
            if det_resp and det_resp.status_code == 200:
                try:
                    detail_data = det_resp.json().get("data", {})
                except Exception as exc:
                    logger.debug("TopDev detail JSON decode failed for %s: %s", job_id, exc)

            combined = {**item, **detail_data}
            job = self.parser.parse(combined, url=f"https://topdev.vn/detail-jobs/{job_id}")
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
                page_new_count += 1
                yield job
