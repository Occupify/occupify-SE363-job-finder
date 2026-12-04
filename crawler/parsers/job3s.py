import hashlib
import re
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup, Tag

from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, parse_salary_text


class Job3sParser(BaseParser):
    """Parses Job3s (job3s.ai / job3s.vn) HTML job cards into JobPosting objects."""

    BASE_URL = "https://job3s.ai"

    def parse(
        self,
        raw_input: Union[dict[str, Any], str, BeautifulSoup, Tag],
        url: str = "",
    ) -> Optional[JobPosting]:
        if isinstance(raw_input, (BeautifulSoup, Tag)):
            card = raw_input
        elif isinstance(raw_input, str) and raw_input.strip():
            soup = BeautifulSoup(raw_input, "html.parser")
            card = soup.select_one("div.screen2__item") or soup
        else:
            return None

        link_tag = card.select_one("div.screen2__name a[href]") or card.select_one(
            "a[href*='-job']"
        )
        if not link_tag:
            return None

        title = link_tag.get_text(" ", strip=True)
        if not title:
            return None

        job_url = (url or link_tag.get("href", "") or "").strip()
        if job_url.startswith("/"):
            job_url = f"{self.BASE_URL}{job_url}"
        if not job_url.startswith("http"):
            return None

        id_match = re.search(r"-job(\d+)", job_url)
        original_id = (
            id_match.group(1)
            if id_match
            else hashlib.md5(job_url.encode("utf-8")).hexdigest()[:12]
        )

        company_el = card.select_one("div.screen2__note span") or card.select_one(
            "div.screen2__note a"
        )
        company_name = (
            company_el.get_text(" ", strip=True) if company_el else "Unknown Company"
        ) or "Unknown Company"

        logo_el = card.select_one("img")
        company_logo: Optional[str] = None
        if logo_el:
            company_logo = (logo_el.get("data-src") or logo_el.get("src") or "").strip() or None
            if company_logo and company_logo.startswith("/"):
                company_logo = f"{self.BASE_URL}{company_logo}"

        # Expiration deadline from "Hạn nộp: DD/MM/YYYY"
        expired_date: Optional[str] = None
        time_el = card.select_one("div.screen2__time")
        if time_el:
            date_m = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", time_el.get_text(" ", strip=True))
            if date_m:
                expired_date = date_m.group(1)

        # Parse tag spans: expiration status, salary, experience, optional location
        is_closed = False
        salary_raw: Optional[str] = None
        experience: Optional[str] = None
        locations: List[str] = []

        for span in card.select("div.screen2__job span"):
            txt = span.get_text(" ", strip=True)
            if not txt:
                continue
            low = txt.lower()
            if "đã hết hạn" in low or "hết hạn" in low:
                is_closed = True
            elif any(
                k in low
                for k in ("thỏa thuận", "thoả thuận", "triệu", "usd", "$", "vnd", "tới ", "trên ")
            ):
                if salary_raw is None:
                    salary_raw = txt
            elif "kinh nghiệm" in low or re.search(r"\d+\s*năm", low):
                if experience is None:
                    experience = txt
            else:
                locations.append(txt)

        if not locations:
            loc_m = re.search(r"làm việc tại\s+(.+?)(?:\s+thu nhập|$)", title, re.IGNORECASE)
            if loc_m:
                loc_str = loc_m.group(1).strip(" ,.-")
                if loc_str:
                    locations = [p.strip() for p in re.split(r"[,/|]", loc_str) if p.strip()]
        if not locations:
            locations = ["Vietnam"]

        salary_info: SalaryInfo = parse_salary_text(salary_raw or "Thỏa thuận")

        return JobPosting(
            id=f"job3s:{original_id}",
            source="job3s",
            original_id=original_id,
            url=job_url,
            title=title,
            company_name=company_name,
            company_logo=company_logo,
            locations=locations,
            salary=salary_info,
            experience=experience,
            expired_date=expired_date,
            is_closed=is_closed,
            description_text=f"{title} tại {company_name}",
        )
