import logging
from typing import Generator, Dict, Any, Optional
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.topdev import TopDevParser
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class TopDevCrawler(BaseCrawler):
    """Crawler for TopDev tech recruitment platform via its direct REST API."""

    source = "topdev"
    base_url = "https://api.topdev.vn/td/v2"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = TopDevParser()

    def get_job_urls(self, max_pages: Optional[int] = 5) -> Generator[Dict[str, Any], None, None]:
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://topdev.vn/",
            "Origin": "https://topdev.vn",
        }
        pages = max_pages or 5
        for page in range(1, pages + 1):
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
            for item in jobs:
                yield item

    def crawl(
        self,
        max_pages: Optional[int] = None,
        limit: Optional[int] = None,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        count = 0
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://topdev.vn/",
        }
        for item in self.get_job_urls(max_pages=max_pages):
            if limit and count >= limit:
                break
            job_id = item.get("id")
            if not job_id:
                continue

            detail_data = {}
            det_url = f"{self.base_url}/jobs/{job_id}"
            det_resp = self.fetch(det_url, headers=headers)
            if det_resp and det_resp.status_code == 200:
                try:
                    detail_data = det_resp.json().get("data", {})
                except Exception:
                    pass

            combined = {**item, **detail_data}
            job = self.parser.parse(combined, url=f"https://topdev.vn/detail-jobs/{job_id}")
            if job:
                count += 1
                yield job
