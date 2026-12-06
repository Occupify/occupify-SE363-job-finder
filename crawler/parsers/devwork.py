import hashlib
import re
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup, Tag

from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class DevworkParser(BaseParser):
    """Parses Devwork.vn HTML job listing cards into JobPosting objects."""

    BASE_URL = "https://devwork.vn"

    def parse(
        self,
        raw_input: Union[dict[str, Any], str, BeautifulSoup, Tag],
        url: str = "",
    ) -> Optional[JobPosting]:
        if isinstance(raw_input, (BeautifulSoup, Tag)):
            card = raw_input
        elif isinstance(raw_input, str) and raw_input.strip():
            soup = BeautifulSoup(raw_input, "html.parser")
            card = soup.select_one("div.listing") or soup
        else:
            return None

        link_tag = card.find("a", href=re.compile(r"/viec-lam/\d+/"))
        if not link_tag:
            return None

        title_el = card.select_one("div.listing-title h4") or card.select_one("h4")
        title = title_el.get_text(" ", strip=True) if title_el else ""
        if not title:
            return None

        job_url = (url or link_tag.get("href", "") or "").strip()
        if job_url.startswith("/"):
            job_url = f"{self.BASE_URL}{job_url}"
        if not job_url.startswith("http"):
            return None

        id_match = re.search(r"/viec-lam/(\d+)/", job_url)
        original_id = (
            id_match.group(1)
            if id_match
            else hashlib.md5(job_url.encode("utf-8")).hexdigest()[:12]
        )

        company_name = "Unknown Company"
        company_logo: Optional[str] = None
        logo_el = card.select_one("div.listing-logo img")
        if logo_el:
            alt_text = (logo_el.get("alt") or "").strip()
            if alt_text:
                company_name = alt_text
            src = (logo_el.get("src") or "").strip()
            if src:
                ipx_m = re.search(r"/_ipx/[^/]+/(https?://.+)$", src)
                if ipx_m:
                    company_logo = ipx_m.group(1)
                elif src.startswith("/"):
                    company_logo = f"{self.BASE_URL}{src}"
                elif src.startswith("http"):
                    company_logo = src

        # Devwork uses salaryVip, salaryPrenium, or salary on <li>
        salary_el = card.select_one(
            "ul.listing-icons li[class*='salary'], li.salaryVip, li.salaryPrenium, li.salary"
        )
        salary_raw = salary_el.get_text(" ", strip=True) if salary_el else "Thỏa thuận"
        salary_info: SalaryInfo = parse_salary_text(salary_raw)

        locations: List[str] = []
        loc_el = card.select_one("ul.listing-icons li.location, li.location")
        if loc_el:
            loc_text = loc_el.get_text(" ", strip=True)
            if loc_text:
                locations = [
                    part.strip()
                    for part in re.split(r"[,/|]", loc_text)
                    if part.strip()
                ]
        if not locations:
            locations = ["Vietnam"]

        skills: List[str] = []
        for sk_el in card.select("div[class*='skill'] a"):
            sk = sk_el.get_text(" ", strip=True)
            if sk and sk not in skills:
                skills.append(sk)

        desc_el = card.select_one("div.job-description")
        description_text = (
            clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"
        )

        return JobPosting(
            id=f"devwork:{original_id}",
            source="devwork",
            original_id=original_id,
            url=job_url,
            title=title,
            company_name=company_name,
            company_logo=company_logo,
            locations=locations,
            salary=salary_info,
            skills=skills,
            description_text=description_text,
        )
