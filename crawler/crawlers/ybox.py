import logging
import re
from typing import Generator, Dict, Any, Optional, Set, Callable, List
from bs4 import BeautifulSoup
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.parsers.ybox import YboxParser, extract_initial_state
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter

logger = logging.getLogger(__name__)

_POST_GROUPS = (
    "NewestPosts",
    "HighlightPosts",
    "SelectivePosts",
    "RecommendedPost30",
    "RecommendedPost15",
)


class YboxCrawler(BaseCrawler):
    """Crawler for Ybox student & young professional job platform."""

    source = "ybox"
    BASE_URL = "https://ybox.vn"
    ALLOWED_HOSTS = {"ybox.vn", "www.ybox.vn"}
    LISTING_URL = "https://ybox.vn/tuyen-dung"

    def __init__(self, **kwargs):
        kwargs.setdefault("domain_name", "ybox")
        kwargs.setdefault("impersonate", "chrome124")
        super().__init__(**kwargs)
        self.parser = YboxParser()

    def _build_listing_url(self, page: int) -> str:
        if page <= 1:
            return self.LISTING_URL
        return f"{self.LISTING_URL}?page={page}"

    def _extract_edges_from_response(self, resp: Any) -> List[Dict[str, Any]]:
        """Extract job edges from Ybox SSR HTML (__INITIAL_STATE__ or anchor links) or JSON payload."""
        edges: List[Dict[str, Any]] = []
        html = getattr(resp, "text", None) or ""

        # 1. Preferred: SSR window.__INITIAL_STATE__ on https://ybox.vn/tuyen-dung
        if html:
            state = extract_initial_state(html)
            if isinstance(state, dict):
                app = state.get("app")
                initial_posts = app.get("initialPosts") if isinstance(app, dict) else None
                if isinstance(initial_posts, dict):
                    for group in _POST_GROUPS:
                        group_obj = initial_posts.get(group)
                        group_edges = group_obj.get("edges") if isinstance(group_obj, dict) else None
                        if isinstance(group_edges, list):
                            edges.extend(e for e in group_edges if isinstance(e, dict))

            # 2. Fallback: HTML anchor links <a href="/tuyen-dung/...">
            if not edges:
                soup = BeautifulSoup(html, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = str(a["href"]).split("#")[0].strip()
                    if not href.startswith("/tuyen-dung/") and not href.startswith(f"{self.LISTING_URL}/"):
                        continue
                    slug_part = href.split("/tuyen-dung/", 1)[1].strip("/")
                    if not slug_part or "/" in slug_part:
                        continue
                    m = re.search(r"([0-9a-f]{24})$", slug_part)
                    pid = m.group(1) if m else slug_part
                    title = a.get_text(strip=True)
                    full_url = f"{self.BASE_URL}{href}" if href.startswith("/") else href
                    edges.append({"_id": pid, "slug": slug_part, "title": title, "url": full_url})

        # 3. Legacy/mock JSON fallback if response is JSON without HTML
        if not edges and hasattr(resp, "json"):
            try:
                data = resp.json()
                if isinstance(data, dict):
                    data_obj = data.get("data")
                    all_posts = data_obj.get("AllPosts") if isinstance(data_obj, dict) else None
                    if isinstance(all_posts, dict):
                        for group in _POST_GROUPS:
                            group_obj = all_posts.get(group)
                            group_edges = group_obj.get("edges") if isinstance(group_obj, dict) else None
                            if isinstance(group_edges, list):
                                edges.extend(e for e in group_edges if isinstance(e, dict))
            except Exception:
                pass

        return edges

    def get_job_urls(
        self,
        max_pages: Optional[int] = None,
        start_page: int = 1,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
    ) -> Generator[Dict[str, Any], None, None]:
        seen: Set[str] = set()
        page = start_page
        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info("[Ybox] Reached max_pages (%d).", max_pages)
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[Ybox] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break
            self.current_page = page
            if on_page_start:
                on_page_start(page)

            url = self._build_listing_url(page)
            resp = self.fetch(url)
            if not resp or resp.status_code != 200:
                logger.warning(f"[Ybox] Page {page} status {resp.status_code if resp else 'No resp'} ({url})")
                break

            try:
                edges = self._extract_edges_from_response(resp)
            except Exception as exc:
                logger.warning(f"[Ybox] Failed to extract edges on page {page}: {exc}")
                break
            found = 0
            for edge in edges:
                pid = edge.get("_id") or edge.get("id") or edge.get("slug")
                if pid and pid not in seen:
                    seen.add(pid)
                    found += 1
                    yield edge

            if found == 0:
                logger.info(f"[Ybox] No new posts on page {page}. Ending crawl.")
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
        for edge in self.get_job_urls(
            max_pages=max_pages,
            start_page=start_page,
            on_page_start=on_page_start,
            max_safety_pages=max_safety_pages,
        ):
            if limit and count >= limit:
                break

            pid = edge.get("_id") or edge.get("id") or edge.get("slug")
            if pid:
                composite_id = f"ybox:{pid}"
                if self.redis_dedup and self.redis_dedup.is_seen(composite_id):
                    continue
                if existing_ids and composite_id in existing_ids:
                    continue

            detail_url = edge.get("url") or (
                f"{self.LISTING_URL}/{edge['slug']}"
                if edge.get("slug")
                else f"{self.LISTING_URL}/{pid}"
            )
            if not self.is_allowed_url(detail_url, self.ALLOWED_HOSTS):
                logger.warning("[Ybox] Skipping off-origin or non-HTTP(S) detail URL: %s", detail_url)
                continue

            self.sleep()
            det_resp = self.fetch(detail_url)
            job = None
            if det_resp and det_resp.status_code == 200:
                try:
                    job = self.parser.parse(det_resp.text, url=detail_url)
                except Exception as e:
                    logger.warning(f"[Ybox] Failed to parse detail page {detail_url}: {e}")

            # Fallback to edge data if detail failed
            if not job:
                try:
                    job = self.parser.parse(edge, url=detail_url)
                except Exception as e:
                    logger.warning(f"[Ybox] Failed to parse edge {pid}: {e}")
                    continue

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
                yield job
