import time
import random
import logging
import urllib.parse
from abc import ABC, abstractmethod
from typing import Generator, Iterable, Optional, List, Any, Callable, Set
from curl_cffi import requests
from crawler.config import (
    DEFAULT_HEADERS,
    REQUEST_TIMEOUT,
    DEFAULT_DELAY_MIN,
    DEFAULT_DELAY_MAX,
    DEFAULT_MAX_RETRIES,
    IMPERSONATE_PROFILES,
    DOMAIN_CRAWL_POLICIES,
)
from crawler.models.job import JobPosting
from crawler.storage.crawler_logger import CrawlerLogger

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
        self.crawler_name = (domain_name or getattr(self, "source", None) or self.__class__.__name__.replace("Crawler", "")).lower().strip()
        self.crawler_logger = CrawlerLogger.get_logger(self.crawler_name)
        # Apply domain-specific policy if available
        policy = DOMAIN_CRAWL_POLICIES.get(self.crawler_name, {})
        self.delay_min = delay_min if delay_min is not None else policy.get("delay_min", DEFAULT_DELAY_MIN)
        self.delay_max = delay_max if delay_max is not None else policy.get("delay_max", DEFAULT_DELAY_MAX)
        self.cooldown_on_block = policy.get("cooldown_on_block", 30.0)
        self.max_retries = max_retries
        self.timeout = timeout
        self.impersonate = impersonate or random.choice(IMPERSONATE_PROFILES)
        self.redis_dedup = redis_dedup
        self.current_page: int = 1
        self._init_session()

    def log_success(self, job: JobPosting, elapsed_ms: float = 0.0, url: Optional[str] = None) -> None:
        """Logs a successful scrape event to the crawler's dedicated log file."""
        self.crawler_logger.log_success(job, elapsed_ms=elapsed_ms, url=url)

    @staticmethod
    def is_allowed_url(url: str, allowed_hosts: Iterable[str]) -> bool:
        """Validates that a URL uses http(s) and its hostname is in the allowed_hosts allowlist."""
        if not isinstance(url, str) or not url.strip():
            return False
        try:
            parsed = urllib.parse.urlparse(url.strip())
        except ValueError:
            return False
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            return False
        allowed = {h.lower() for h in allowed_hosts if h}
        return hostname in allowed

    def _init_session(self) -> None:
        """Initializes or resets HTTP session with fresh headers and TLS profile."""
        profile = self.impersonate or random.choice(IMPERSONATE_PROFILES)
        self.session = requests.Session(impersonate=profile)
        # Preserve curl_cffi's impersonated User-Agent and sec-ch-ua for TLS fingerprint consistency
        headers = {
            k: v
            for k, v in DEFAULT_HEADERS.items()
            if k.lower() in ("accept-language", "accept")
        }
        self.session.headers.update(headers)
        logger.debug(f"Initialized crawler session with profile={profile}")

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

        self.last_latency_ms: float = 0.0
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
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

                self.last_latency_ms = (time.time() - t0) * 1000.0

                if resp.status_code == 200:
                    return resp

                # Handle Rate Limit (429) or Cloudflare / PerimeterX Block (403)
                elif resp.status_code in [429, 403]:
                    if resp.status_code == 403:
                        cf_mitigated = ((resp.headers.get("cf-mitigated") if resp.headers else None) or "").lower()
                        body_head = (getattr(resp, "text", None) or "")[:2000].lower()
                        if (
                            "challenge" in cf_mitigated
                            or "just a moment" in body_head
                            or "attention required! | cloudflare" in body_head
                        ):
                            self.crawler_logger.log_error(
                                error_code=resp.status_code,
                                error_message="WAF/Cloudflare challenge detected — failing fast without retry",
                                url=url,
                                elapsed_ms=self.last_latency_ms,
                            )
                            logger.warning(
                                f"WAF/Cloudflare challenge detected — failing fast without retry (HTTP 403) on {url}"
                            )
                            return resp
                    self.crawler_logger.log_error(
                        error_code=resp.status_code,
                        error_message=f"WAF Rate Limit / Challenge (attempt {attempt}/{self.max_retries})",
                        url=url,
                        elapsed_ms=self.last_latency_ms,
                    )
                    wait_time = self.cooldown_on_block + random.uniform(2.0, 8.0)
                    logger.warning(
                        f"Rate limit / WAF challenge (HTTP {resp.status_code}) on {url}. "
                        f"Cooling down for {wait_time:.1f}s and regenerating session (attempt {attempt}/{self.max_retries})..."
                    )
                    time.sleep(wait_time)
                    # Rotate TLS fingerprint
                    self.impersonate = random.choice(IMPERSONATE_PROFILES)
                    self._init_session()
                    req_headers = dict(self.session.headers)
                    if headers:
                        req_headers.update(headers)

                # Server transient errors (500, 502, 503, 504)
                elif resp.status_code in [500, 502, 503, 504]:
                    self.crawler_logger.log_error(
                        error_code=resp.status_code,
                        error_message=f"Server Error {resp.status_code} (attempt {attempt}/{self.max_retries})",
                        url=url,
                        elapsed_ms=self.last_latency_ms,
                    )
                    wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                    logger.warning(
                        f"Request to {url} failed with {resp.status_code}. Retrying in {wait_time:.1f}s (attempt {attempt}/{self.max_retries})"
                    )
                    time.sleep(wait_time)
                else:
                    self.crawler_logger.log_error(
                        error_code=resp.status_code,
                        error_message=f"Unhandled status {resp.status_code}",
                        url=url,
                        elapsed_ms=self.last_latency_ms,
                    )
                    logger.error(f"Request to {url} returned unhandled status {resp.status_code}")
                    return resp
            except Exception as e:
                self.last_latency_ms = (time.time() - t0) * 1000.0
                self.crawler_logger.log_error(
                    error_code="EXCEPTION",
                    error_message=str(e),
                    url=url,
                    elapsed_ms=self.last_latency_ms,
                )
                wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                logger.warning(
                    f"Exception fetching {url}: {e}. Retrying in {wait_time:.1f}s (attempt {attempt}/{self.max_retries})"
                )
                time.sleep(wait_time)

        self.crawler_logger.log_error(
            error_code="MAX_RETRIES",
            error_message=f"Exhausted {self.max_retries} attempts",
            url=url,
        )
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
