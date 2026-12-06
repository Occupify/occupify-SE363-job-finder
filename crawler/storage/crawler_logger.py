import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Union

# Base logs directory inside repo
LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "crawlers"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class CrawlerLogger:
    """
    Dedicated per-crawler logger writing inline structured logs to:
    logs/crawlers/<crawler_name>.log

    Entry types:
    - SUCCESS: Scrape elapsed time (ms) and scraped job data.
    - ERROR: Failure HTTP error code or exception and error message.
    """

    _instances: Dict[str, "CrawlerLogger"] = {}

    def __init__(self, crawler_name: str, logs_dir: Optional[Path] = None):
        self.crawler_name = crawler_name.lower().strip()
        self.logs_dir = logs_dir or LOGS_DIR
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.logs_dir / f"{self.crawler_name}.log"

    @classmethod
    def get_logger(cls, crawler_name: str, logs_dir: Optional[Path] = None) -> "CrawlerLogger":
        key = crawler_name.lower().strip()
        if key not in cls._instances:
            cls._instances[key] = cls(key, logs_dir=logs_dir)
        return cls._instances[key]

    def log_success(
        self,
        job_data: Union[Dict[str, Any], Any],
        elapsed_ms: float,
        url: Optional[str] = None,
    ) -> None:
        """Writes a single-line inline SUCCESS log entry."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Extract fields from dict or JobPosting model
        if hasattr(job_data, "id"):
            jid = getattr(job_data, "id", "")
            title = getattr(job_data, "title", "")
            company = getattr(job_data, "company_name", "")
            sal_obj = getattr(job_data, "salary", None)
            if getattr(job_data, "salary_raw", None):
                salary = job_data.salary_raw
            elif sal_obj and getattr(sal_obj, "raw", None):
                salary = sal_obj.raw
            elif sal_obj and (getattr(sal_obj, "min_value", None) or getattr(sal_obj, "max_value", None)):
                salary = f"{sal_obj.min_value or ''} - {sal_obj.max_value or ''} {sal_obj.currency}".strip()
            else:
                salary = "Thương lượng"
            level = getattr(job_data, "job_level", "")
            role = getattr(job_data, "role_category", "")
            target_url = url or getattr(job_data, "url", "")
            raw_locs = getattr(job_data, "locations", None) or []
        else:
            jid = job_data.get("id", "")
            title = job_data.get("title", "")
            company = job_data.get("company_name", "")
            salary = job_data.get("salary_raw", "")
            level = job_data.get("job_level", "")
            role = job_data.get("role_category", "")
            target_url = url or job_data.get("url", "")
            raw_locs = job_data.get("locations", "")

        if isinstance(raw_locs, (list, tuple)):
            loc_str = ", ".join(str(x).strip() for x in raw_locs if str(x).strip())
        else:
            loc_str = str(raw_locs or "").strip()

        # Sanitize single quotes and linebreaks for inline safety
        clean_title = str(title).replace("\n", " ").replace('"', "'").strip()
        clean_company = str(company).replace("\n", " ").replace('"', "'").strip()
        clean_salary = str(salary).replace("\n", " ").strip() or "N/A"
        clean_loc = loc_str.replace("\n", " ").replace('"', "'").strip() or "N/A"

        line = (
            f"[{now_str}] [SUCCESS] time={elapsed_ms:.1f}ms | id={jid} | "
            f'title="{clean_title}" | company="{clean_company}" | salary="{clean_salary}" | '
            f"level={level or 'N/A'} | role={role or 'N/A'} | url={target_url} | "
            f'location="{clean_loc}"\n'
        )

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line)

    def log_error(
        self,
        error_code: Union[int, str],
        error_message: str,
        url: str = "",
        elapsed_ms: Optional[float] = None,
    ) -> None:
        """Writes a single-line inline ERROR log entry."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_msg = str(error_message).replace("\n", " ").replace('"', "'").strip()
        time_str = f"time={elapsed_ms:.1f}ms | " if elapsed_ms is not None else ""

        line = (
            f"[{now_str}] [ERROR] {time_str}code={error_code} | "
            f'message="{clean_msg}" | url={url}\n'
        )

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line)
