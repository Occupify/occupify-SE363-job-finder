import hashlib
import re
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup, Tag

from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class JobokoParser(BaseParser):
    """Parses Joboko (vn.joboko.com) HTML job cards into JobPosting objects."""

    BASE_URL = "https://vn.joboko.com"

    def parse(
        self,
        raw_input: Union[dict[str, Any], str, BeautifulSoup, Tag],
        url: str = "",
    ) -> Optional[JobPosting]:
        if isinstance(raw_input, (BeautifulSoup, Tag)):
            card = raw_input
        elif isinstance(raw_input, str) and raw_input.strip():
            soup = BeautifulSoup(raw_input, "html.parser")
            card = soup.select_one("div.item") or soup
        else:
            return None

        link_tag = card.select_one("h2.item-title a[href]") or card.select_one(
            "a[href*='-xvi']"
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

        original_id = (card.get("data-jid") or "").strip() if isinstance(card, Tag) else ""
        if not original_id:
            id_match = re.search(r"xvi(\d+)", job_url)
            original_id = (
                id_match.group(1)
                if id_match
                else hashlib.md5(job_url.encode("utf-8")).hexdigest()[:12]
            )

        company_name = "Unknown Company"
        comp_container = card.select_one("div.item-company")
        if comp_container:
            comp_span = comp_container.select_one("span:not(.xco)")
            comp_text = (
                comp_span.get_text(" ", strip=True)
                if comp_span
                else comp_container.get_text(" ", strip=True)
            )
            if comp_text:
                company_name = comp_text

        company_logo: Optional[str] = None
        logo_el = card.select_one("div.item-logo img")
        if logo_el:
            logo_src = (logo_el.get("data-lazy") or logo_el.get("src") or "").strip()
            if logo_src and not logo_src.startswith("data:"):
                company_logo = (
                    f"{self.BASE_URL}{logo_src}" if logo_src.startswith("/") else logo_src
                )

        locations: List[str] = []
        addr_el = card.select_one("div.item-address")
        if addr_el:
            addr_text = addr_el.get_text(" ", strip=True)
            if addr_text:
                locations = [
                    part.strip()
                    for part in re.split(r"[,/|]", addr_text)
                    if part.strip()
                ]
        if not locations:
            locations = ["Vietnam"]

        rate_el = card.select_one("div.item-rate")
        salary_raw = rate_el.get_text(" ", strip=True) if rate_el else "Thỏa thuận"
        salary_info: SalaryInfo = parse_salary_text(salary_raw)

        desc_el = card.select_one("div.item-text")
        description_text = (
            clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"
        )

        expired_date: Optional[str] = None
        date_el = card.select_one("span.item-date")
        if date_el:
            expired_date = (
                (date_el.get("data-value") or "").strip()
                or date_el.get_text(" ", strip=True)
                or None
            )

        return JobPosting(
            id=f"joboko:{original_id}",
            source="joboko",
            original_id=original_id,
            url=job_url,
            title=title,
            company_name=company_name,
            company_logo=company_logo,
            locations=locations,
            salary=salary_info,
            expired_date=expired_date,
            description_text=description_text,
        )
