import logging
from typing import Generator, Dict, Any, Optional
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.ybox import YboxParser
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class YboxCrawler(BaseCrawler):
    """Crawler for Ybox student & young professional job platform."""

    source = "ybox"
    community_id = "5a4542f355ae5009afa5a3ec"  # Tuyển dụng community ID

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parser = YboxParser()

    def get_job_urls(self, max_pages: Optional[int] = 5) -> Generator[Dict[str, Any], None, None]:
        seen = set()
        pages = max_pages or 5
        for page in range(1, pages + 1):
            url = f"https://cdn-api.ybox.vn/post/communityId_{self.community_id}-newest_25-highlight_15-selective_10-page_{page}.json"
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[Ybox] Page {page} status {resp.status_code if resp else 'No resp'}")
                break

            try:
                data = resp.json().get("data", {}).get("AllPosts", {})
            except Exception as e:
                logger.error(f"[Ybox] JSON decode error page {page}: {e}")
                break

            found = 0
            # Harvest from Newest, Highlight, and Selective
            for group in ["NewestPosts", "HighlightPosts", "SelectivePosts"]:
                edges = data.get(group, {}).get("edges", [])
                for edge in edges:
                    pid = edge.get("_id")
                    if pid and pid not in seen:
                        seen.add(pid)
                        found += 1
                        yield edge

            if found == 0:
                break

    def crawl(
        self,
        max_pages: Optional[int] = None,
        limit: Optional[int] = None,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        count = 0
        for edge in self.get_job_urls(max_pages=max_pages):
            if limit and count >= limit:
                break

            pid = edge.get("_id")
            detail_url = f"https://ybox.vn/tuyen-dung/{pid}"
            det_resp = self.fetch(detail_url)
            job = None
            if det_resp and det_resp.status_code == 200:
                job = self.parser.parse(det_resp.text, url=detail_url)

            # Fallback to edge data if detail failed
            if not job:
                job = self.parser.parse(edge, url=detail_url)

            if job:
                count += 1
                yield job
