import re
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, Tuple
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


def parse_date_string(date_str: Optional[str]) -> Optional[datetime]:
    """
    Parses various date formats returned by job platforms into UTC datetime.
    Supports ISO 8601, dd/mm/yyyy, and relative strings ('X ngày trước', '3 days ago').
    """
    if not date_str or not date_str.strip():
        return None

    s = date_str.strip()

    # 1. ISO 8601 formats (e.g. 2026-10-10T18:48:08+07:00, 2026-11-04T23:59:59Z, 2026-10-05)
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    now = datetime.now(timezone.utc)

    # 2. dd/mm/yyyy or dd-mm-yyyy
    d_match = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if d_match:
        try:
            day, month, year = int(d_match.group(1)), int(d_match.group(2)), int(d_match.group(3))
            return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc)
        except ValueError:
            pass

    # 3. Relative date handling
    s_lower = s.lower()
    if any(k in s_lower for k in ["hôm nay", "just posted", "vừa xong", "today", "vừa đăng"]):
        return now

    if any(k in s_lower for k in ["hôm qua", "yesterday"]):
        return now - timedelta(days=1)

    days_match = re.search(r"(\d+)\s*(?:ngày trước|days ago|ngày)", s_lower)
    if days_match:
        days = int(days_match.group(1))
        return now - timedelta(days=days)

    hours_match = re.search(r"(\d+)\s*(?:giờ trước|hours ago|h trước)", s_lower)
    if hours_match:
        hours = int(hours_match.group(1))
        return now - timedelta(hours=hours)

    return None


class JobFreshnessFilter:
    """
    Evaluates job postings for activity and freshness.
    Discards postings that are closed or older than max_age_days.
    """

    @staticmethod
    def is_active(
        job: JobPosting,
        max_age_days: int = 30,
        now: Optional[datetime] = None,
        close_within_days: Optional[int] = 7,
    ) -> Tuple[bool, str]:
        """
        Determines whether a job posting is active and fresh.
        Returns: (is_active: bool, reason: str)
        """
        current_time = now or datetime.now(timezone.utc)

        # 1. Check explicit closure flag
        if job.is_closed:
            return False, "Job is closed / recruit closed"

        # 2. Check explicit expiration deadline
        exp_dt = parse_date_string(job.expired_date) if job.expired_date else None
        if exp_dt:
            if exp_dt < current_time:
                return False, f"Expired on {job.expired_date}"
            if close_within_days is not None and exp_dt >= current_time + timedelta(days=close_within_days):
                return False, f"Closing date {job.expired_date} is outside +{close_within_days}d window"
            return True, "Active"

        # 3. Check publication age cutoff (fallback when expired_date is None or unparseable)
        if job.posted_date and max_age_days > 0:
            post_dt = parse_date_string(job.posted_date)
            if post_dt:
                age_days = (current_time - post_dt).days
                if age_days > max_age_days:
                    return False, f"Outdated (posted {age_days}d ago > {max_age_days}d cutoff)"

        return True, "Active"
