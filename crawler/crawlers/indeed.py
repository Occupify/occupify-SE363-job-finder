import re
import json
import logging
from pathlib import Path
from typing import Generator, Optional, Set, Callable, List
from bs4 import BeautifulSoup
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.indeed import IndeedParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class IndeedCrawler(BaseCrawler):
    BASE_URL = "https://vn.indeed.com"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "indeed")
        super().__init__(**kwargs)
        self.parser = IndeedParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 1
        self._taxonomy = self._load_taxonomy()

    def _load_taxonomy(self) -> dict:
        repo_root = Path(__file__).resolve().parent.parent.parent
        p = repo_root / "roles.json"
        if not p.exists():
            p = repo_root / "config" / "roles.json"
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _get_keywords_for_domain(self, domain: str = "software", query: Optional[str] = None) -> List[str]:
        if query:
            return [query]
        if domain in self._taxonomy:
            return self._taxonomy[domain]
        # Fallback to general software keywords
        all_kw = []
        for kw_list in self._taxonomy.values():
            all_kw.extend(kw_list[:5])
        return all_kw or ["software engineer", "developer", "backend", "frontend", "data", "ai", "devops"]

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        domain: str = "software",
        start_page: int = 1,
        max_age_days: int = 30,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        total_yielded = 0
        keywords = self._get_keywords_for_domain(domain=domain, query=query)

        logger.info(
            f"Starting Indeed Vietnam crawl: domain='{domain}', query='{query or ''}', "
            f"limit={limit}, max_age_days={max_age_days}, total_keywords={len(keywords)}"
        )

        seen_on_this_run: Set[str] = set()

        for kw_idx, kw in enumerate(keywords):
            if limit is not None and total_yielded >= limit:
                logger.info(f"Reached limit ({limit}) on Indeed.")
                break

            self.current_page = kw_idx + 1
            if on_page_start:
                on_page_start(self.current_page)

            search_url = f"{self.BASE_URL}/jobs?q={kw.replace(' ', '+')}&sort=date"
            logger.info(f"Querying Indeed keyword ({kw_idx + 1}/{len(keywords)}): '{kw}'")

            resp = self.fetch(search_url)
            if not resp or resp.status_code != 200:
                logger.warning(f"Failed to fetch Indeed search for keyword '{kw}'")
                continue

            # Parse results from mosaicProviderJobCardsModel or HTML
            job_keys = []
            m = re.search(r'window\.mosaic\.providerData\[\"mosaic-provider-jobcards\"\]\s*=\s*(\{.*?\});', resp.text)
            if m:
                try:
                    data = json.loads(m.group(1))
                    results = data.get("metaData", {}).get("mosaicProviderJobCardsModel", {}).get("results", [])
                    for r in results:
                        jk = r.get("jobkey")
                        is_expired = bool(r.get("expired"))
                        if jk and not is_expired:
                            job_keys.append(jk)
                except Exception as e:
                    logger.debug(f"Failed to extract mosaic jobkeys: {e}")

            if not job_keys:
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.select("a[data-jk]"):
                    jk = a.get("data-jk")
                    if jk and jk not in job_keys:
                        job_keys.append(jk)

            logger.info(f"Found {len(job_keys)} candidate jobkeys for '{kw}'")

            for jk in job_keys:
                if limit is not None and total_yielded >= limit:
                    return

                composite_id = f"indeed:{jk}"
                if composite_id in seen_on_this_run:
                    continue
                seen_on_this_run.add(composite_id)

                # 1. Redis pre-check
                if self.redis_dedup.is_seen(composite_id):
                    logger.debug(f"[REDIS SKIP] Job {composite_id} already crawled.")
                    continue

                if existing_ids and composite_id in existing_ids:
                    continue

                # Fetch hydrated detail via vjk query parameter
                self.sleep()
                vjk_url = f"{self.BASE_URL}/jobs?q={kw.replace(' ', '+')}&vjk={jk}"
                detail_resp = self.fetch(vjk_url)
                if not detail_resp or detail_resp.status_code != 200:
                    continue

                posting = self.parser.parse(detail_resp.text, url=vjk_url)
                if not posting:
                    continue

                # 2. Freshness & Inactive Check
                is_active, reason = JobFreshnessFilter.is_active(posting, max_age_days=max_age_days)
                if not is_active:
                    logger.info(f"[FRESHNESS DROP] Skipping {posting.id} ({posting.title}): {reason}")
                    continue

                # 3. Atomic Redis Commit before storage
                if not self.redis_dedup.add_id(posting.id):
                    logger.debug(f"[REDIS DEDUP] Concurrent duplicate dropped: {posting.id}")
                    continue

                total_yielded += 1
                yield posting
