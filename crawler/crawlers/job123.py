import logging
from typing import Generator, Optional
from bs4 import BeautifulSoup
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.job123 import OneTwoThreeJobParser
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class OneTwoThreeJobCrawler(BaseCrawler):
    """Crawler for 123job.vn recruitment platform."""

    source = "123job"
    base_url = "https://123job.vn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = OneTwoThreeJobParser()

    def get_job_urls(self, max_pages: Optional[int] = 5) -> Generator[str, None, None]:
        seen = set()
        pages = max_pages or 5
        for page in range(1, pages + 1):
            url = f"{self.base_url}/tuyen-dung?k=IT&page={page}"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[123job] Page {page} status {resp.status_code if resp else 'No resp'}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            found = 0
            for a in soup.find_all("a", href=True):
                href = a.get("href")
                if "/viec-lam/" in href:
                    clean_url = href.split("?")[0]
                    if clean_url not in seen:
                        seen.add(clean_url)
                        found += 1
                        yield clean_url

            if found == 0:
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
