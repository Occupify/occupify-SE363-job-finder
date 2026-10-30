import logging
import re
from typing import Generator, List, Optional
from bs4 import BeautifulSoup
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.jobsgo import JobsGOParser
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class JobsGOCrawler(BaseCrawler):
    """Crawler for JobsGO recruitment portal."""

    source = "jobsgo"
    base_url = "https://jobsgo.vn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = JobsGOParser()

    def get_job_urls(self, max_pages: Optional[int] = 5) -> Generator[str, None, None]:
        seen = set()
        pages = max_pages or 5
        for page in range(1, pages + 1):
            url = f"{self.base_url}/viec-lam.html?q=it+phan+mem&page={page}"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[JobsGO] Page {page} returned status {resp.status_code if resp else 'No resp'}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            found_count = 0
            for a in soup.find_all("a", href=True):
                href = a.get("href")
                if "/viec-lam/" in href and href.endswith(".html"):
                    full_url = href.split("?")[0]
                    if not full_url.startswith("http"):
                        full_url = f"{self.base_url}{full_url}"
                    if full_url not in seen:
                        seen.add(full_url)
                        found_count += 1
                        yield full_url

            if found_count == 0:
                break

    def crawl(
        self,
        max_pages: Optional[int] = None,
        limit: Optional[int] = None,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        count = 0
        for url in self.get_job_urls(max_pages=max_pages):
            if limit and count >= limit:
                break
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                continue

            job = self.parser.parse(resp.text, url=url)
            if job:
                count += 1
                yield job
