import logging
from typing import Generator, Optional, List, Set, Callable
from crawler.config import DEFAULT_MAX_SAFETY_PAGES
from crawler.crawlers.base import BaseCrawler
from crawler.models.job import JobPosting
from crawler.models.freshness import JobFreshnessFilter
from crawler.parsers.vietnamworks import VietnamWorksParser
from crawler.storage.redis_dedup import RedisDeduplicator

logger = logging.getLogger(__name__)


class VietnamWorksCrawler(BaseCrawler):
    API_URL = "https://ms.vietnamworks.com/job-search/v1.0/search"

    # Job Function Group ID 5 = Công Nghệ Thông Tin / Viễn Thông (IT / Software / CS)
    IT_GROUP_FUNCTION_ID = "5"

    def __init__(self, redis_dedup: Optional[RedisDeduplicator] = None, **kwargs):
        kwargs.setdefault("domain_name", "vietnamworks")
        super().__init__(**kwargs)
        self.parser = VietnamWorksParser()
        self.redis_dedup = redis_dedup or RedisDeduplicator()
        self.current_page = 0

    def crawl(
        self,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        query: Optional[str] = None,
        domain: str = "software",
        sub_function_id: Optional[int] = None,
        hits_per_page: int = 50,
        start_page: int = 0,
        max_age_days: int = 30,
        close_within_days: Optional[int] = None,
        existing_ids: Optional[Set[str]] = None,
        on_page_start: Optional[Callable[[int], None]] = None,
        max_safety_pages: int = DEFAULT_MAX_SAFETY_PAGES,
        **kwargs,
    ) -> Generator[JobPosting, None, None]:
        page = start_page
        total_yielded = 0
        consecutive_old_pages = 0
        seen_ids: Set[str] = set()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Source": "Page-Container",
        }

        retrieve_fields = [
            "jobId", "jobTitle", "company", "companyLogo", "companyName",
            "jobDescription", "jobRequirement", "prettySalary", "salaryMin", "salaryMax",
            "salaryCurrency", "workingLocations", "skills", "benefits", "publishedDate",
            "approvedOn", "expiredDate", "expiredOn", "alias", "jobLevelVI", "jobLevel",
            "yearsOfExperience", "typeWorkingName", "address", "groupJobFunctionsV3", "jobFunctionsV3"
        ]

        filters: List[dict] = []
        if domain == "software":
            filters.append({"field": "groupJobFunctionsV3.groupJobFunctionV3Id", "value": self.IT_GROUP_FUNCTION_ID})
        if sub_function_id is not None:
            filters.append({"field": "jobFunctionsV3.jobFunctionV3Id", "value": str(sub_function_id)})

        # Always order by approvedOn desc to ensure newest jobs are retrieved first
        order = [{"field": "approvedOn", "value": "desc"}]

        logger.info(
            f"Starting VietnamWorks crawl: domain='{domain}', start_page={start_page}, "
            f"query='{query or ''}', limit={limit}, max_pages={max_pages}, max_age_days={max_age_days}"
        )

        while True:
            if max_pages is not None and (page - start_page) >= max_pages:
                logger.info(f"Reached max pages ({max_pages}) for VietnamWorks.")
                break
            if (page - start_page) >= max_safety_pages:
                logger.warning(
                    "[VietnamWorks] Reached max_safety_pages ceiling (%d); halting to prevent infinite loop.",
                    max_safety_pages,
                )
                break

            self.current_page = page
            if on_page_start:
                on_page_start(page)

            payload = {
                "userId": 0,
                "query": query or "",
                "filter": filters,
                "ranges": [],
                "order": order,
                "hitsPerPage": hits_per_page,
                "page": page,
                "retrieveFields": retrieve_fields,
            }

            resp = self.fetch(self.API_URL, method="POST", headers=headers, json_data=payload)
            if not resp or resp.status_code != 200:
                logger.error(f"Failed to fetch VietnamWorks page {page}")
                break

            try:
                data = resp.json()
            except Exception as e:
                logger.error(f"Error parsing VietnamWorks JSON on page {page}: {e}")
                break

            jobs_data = data.get("data", [])
            if not jobs_data:
                logger.info(f"No more jobs returned from VietnamWorks on page {page}.")
                break

            page_active_count = 0
            new_items_on_page = 0

            for raw_item in jobs_data:
                if limit is not None and total_yielded >= limit:
                    logger.info(f"Reached limit ({limit}) for VietnamWorks.")
                    return

                job_id = str(raw_item.get("jobId") or "")
                composite_id = f"vietnamworks:{job_id}"
                if composite_id in seen_ids:
                    continue
                seen_ids.add(composite_id)
                new_items_on_page += 1

                # 1. Redis pre-check
                if self.redis_dedup.is_seen(composite_id):
                    logger.debug(f"[REDIS SKIP] Job {composite_id} already crawled.")
                    continue

                if existing_ids and composite_id in existing_ids:
                    continue

                job = self.parser.parse(raw_item)
                if not job:
                    continue

                # 2. Freshness & Inactive Check
                is_active, reason = JobFreshnessFilter.is_active(
                    job, max_age_days=max_age_days, close_within_days=close_within_days
                )
                if not is_active:
                    logger.info(f"[FRESHNESS DROP] Skipping {job.id} ({job.title}): {reason}")
                    continue

                # 3. Atomic Redis Commit
                if not self.redis_dedup.add_id(job.id):
                    logger.debug(f"[REDIS DEDUP] Concurrent duplicate dropped: {job.id}")
                    continue

                total_yielded += 1
                page_active_count += 1
                yield job

            if new_items_on_page == 0:
                logger.info(f"No new jobs returned from VietnamWorks on page {page}. Ending crawl.")
                break

            if page_active_count == 0:
                consecutive_old_pages += 1
                if consecutive_old_pages >= 3:
                    logger.info("3 consecutive pages yielded 0 active jobs on VietnamWorks. Stopping.")
                    break
            else:
                consecutive_old_pages = 0

            page += 1
            self.sleep()
