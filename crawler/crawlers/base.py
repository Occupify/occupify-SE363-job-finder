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
)
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


class BaseCrawler(ABC):
    def __init__(
        self,
        delay_min: float = DEFAULT_DELAY_MIN,
        delay_max: float = DEFAULT_DELAY_MAX,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: int = REQUEST_TIMEOUT,
        impersonate: str = "chrome124",
    ):
        self.delay_min = delay_min
        self.delay_max = delay_max
        self.max_retries = max_retries
        self.timeout = timeout
        self.impersonate = impersonate
        self.session = requests.Session(impersonate=impersonate)
        self.session.headers.update(DEFAULT_HEADERS)
        self.current_page: int = 1

    def sleep(self) -> None:
        """Sleeps for a random duration between delay_min and delay_max."""
        delay = random.uniform(self.delay_min, self.delay_max)
        time.sleep(delay)

    def fetch(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict] = None,
        json_data: Optional[dict] = None,
        params: Optional[dict] = None,
    ) -> Optional[requests.Response]:
        """Performs a network request with retry and exponential backoff."""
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
                elif resp.status_code in [429, 500, 502, 503, 504]:
                    wait_time = (2 ** attempt) + random.uniform(0.5, 1.5)
                    logger.warning(
                        f"Request to {url} failed with {resp.status_code}. Retrying in {wait_time:.1f}s (attempt {attempt}/{self.max_retries})"
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Request to {url} returned unhandled status {resp.status_code}")
                    return resp
            except Exception as e:
                wait_time = (2 ** attempt) + random.uniform(0.5, 1.5)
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
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
    ) -> Generator[JobPosting, None, None]:
        """Crawl and yield JobPosting objects."""
        pass
