import logging
from typing import Generator, Optional
from bs4 import BeautifulSoup
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.vieclam24h import Vieclam24hParser
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class Vieclam24hCrawler(BaseCrawler):
    """Crawler for Vieclam24h recruitment portal."""

    source = "vieclam24h"
    base_url = "https://vieclam24h.vn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = Vieclam24hParser()

    def get_job_urls(self, max_pages: Optional[int] = 5) -> Generator[str, None, None]:
        seen = set()
        pages = max_pages or 5
        for page in range(1, pages + 1):
            url = f"{self.base_url}/tim-kiem-viec-lam-nhanh?q=developer&page={page}"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[Vieclam24h] Page {page} status {resp.status_code if resp else 'No resp'}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            found = 0
            for a in soup.find_all("a", href=True):
                href = a.get("href")
                if "id" in href and href.endswith(".html") and not href.startswith("http"):
                    clean_path = href.split("?")[0]
                    full_url = f"{self.base_url}{clean_path}"
                    if full_url not in seen:
                        seen.add(full_url)
                        found += 1
                        yield full_url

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
