import time
import random
import logging
from abc import ABC, abstractmethod
from typing import Generator, Optional, List, Any, Callable, Set
from curl_cffi import requests
from crawler.config import (
    DEFAULT_HEADERS,
    REQUEST_TIMEOUT,
    DEFAULT_DELAY_MIN,
    DEFAULT_DELAY_MAX,
    DEFAULT_MAX_RETRIES,
    USER_AGENTS_POOL,
    IMPERSONATE_PROFILES,
    DOMAIN_CRAWL_POLICIES,
)
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class BaseCrawler(ABC):
    def __init__(
        self,
        delay_min: Optional[float] = None,
        delay_max: Optional[float] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: int = REQUEST_TIMEOUT,
        impersonate: Optional[str] = None,
        domain_name: Optional[str] = None,
        redis_dedup: Optional[Any] = None,
        **kwargs: Any,
    ):
        self.redis_dedup = redis_dedup
        # Apply domain-specific policy if available
        policy = DOMAIN_CRAWL_POLICIES.get(domain_name or "", {})
        self.delay_min = delay_min if delay_min is not None else policy.get("delay_min", DEFAULT_DELAY_MIN)
        self.delay_max = delay_max if delay_max is not None else policy.get("delay_max", DEFAULT_DELAY_MAX)
        self.cooldown_on_block = policy.get("cooldown_on_block", 30.0)
        self.max_retries = max_retries
        self.timeout = timeout
        self.impersonate = impersonate or random.choice(IMPERSONATE_PROFILES)
        self.current_page: int = 1
        self._init_session()

    def _init_session(self) -> None:
        """Initializes or resets HTTP session with fresh headers and TLS profile."""
        profile = self.impersonate or random.choice(IMPERSONATE_PROFILES)
        self.session = requests.Session(impersonate=profile)
        headers = dict(DEFAULT_HEADERS)
        headers["User-Agent"] = random.choice(USER_AGENTS_POOL)
        self.session.headers.update(headers)
        logger.debug(f"Initialized crawler session with profile={profile}, UA={headers['User-Agent'][:35]}...")

    def sleep(self) -> None:
        """Sleeps for a random duration with Gaussian/jitter delay to prevent bot pattern detection."""
        base_delay = random.uniform(self.delay_min, self.delay_max)
        jitter = random.gauss(0.1, 0.05)
        delay = max(0.8, base_delay + jitter)
        time.sleep(delay)

    def fetch(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict] = None,
        json_data: Optional[dict] = None,
        params: Optional[dict] = None,
    ) -> Optional[requests.Response]:
        """Performs network request with adaptive retry, 429/403 cooldown, and session rotation."""
        req_headers = dict(self.session.headers)
        if headers:
            req_headers.update(headers)

        for attempt in range(1, self.max_retries + 1):
            try:
                if method.upper() == "POST":
                    resp = self.session.post(
                        url,
                        json=json_data,
                        params=params,
                        headers=req_headers,
                        timeout=self.timeout,
                    )
                else:
                    resp = self.session.get(
                        url,
                        params=params,
                        headers=req_headers,
                        timeout=self.timeout,
                    )

                if resp.status_code == 200:
                    return resp

                # Handle Rate Limit (429) or Cloudflare / PerimeterX Block (403)
                elif resp.status_code in [429, 403]:
                    wait_time = self.cooldown_on_block + random.uniform(2.0, 8.0)
                    logger.warning(
                        f"Rate limit / WAF challenge (HTTP {resp.status_code}) on {url}. "
                        f"Cooling down for {wait_time:.1f}s and regenerating session (attempt {attempt}/{self.max_retries})..."
                    )
                    time.sleep(wait_time)
                    # Rotate TLS fingerprint and User-Agent
                    self.impersonate = random.choice(IMPERSONATE_PROFILES)
                    self._init_session()
                    req_headers = dict(self.session.headers)
                    if headers:
                        req_headers.update(headers)

                # Server transient errors (500, 502, 503, 504)
                elif resp.status_code in [500, 502, 503, 504]:
                    wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                    logger.warning(
                        f"Request to {url} failed with {resp.status_code}. Retrying in {wait_time:.1f}s (attempt {attempt}/{self.max_retries})"
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Request to {url} returned unhandled status {resp.status_code}")
                    return resp
            except Exception as e:
                wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                logger.warning(
                    f"Exception fetching {url}: {e}. Retrying in {wait_time:.1f}s (attempt {attempt}/{self.max_retries})"
                )
                time.sleep(wait_time)

        logger.error(f"Max retries reached for {url}")
        return None

    @abstractmethod
    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        start_page: int = 1,
        max_age_days: int = 30,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        **kwargs: Any,
    ) -> Generator[JobPosting, None, None]:
        pass
