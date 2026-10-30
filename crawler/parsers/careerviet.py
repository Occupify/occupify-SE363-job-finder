import re
from typing import Optional, Union, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class CareerVietParser(BaseParser):
    """Parses CareerViet (CareerBuilder VN) HTML job elements and detail pages."""

    def parse(self, raw_data: Union[str, BeautifulSoup], url: str = "") -> Optional[JobPosting]:
        if isinstance(raw_data, str):
            soup = BeautifulSoup(raw_data, "html.parser")
        else:
            soup = raw_data

        # Determine if raw_data is a listing card or a full detail page
        is_detail = bool(soup.select_one("div.job-detail, div.job-desc, h1.title"))

        if is_detail:
            return self._parse_detail(soup, url)
        else:
            return self._parse_card(soup, url)

    def _parse_card(self, card: BeautifulSoup, url: str = "") -> Optional[JobPosting]:
        link_tag = card.select_one("a.job_link, a.job-title, h2.title a, h3.title a")
        if not link_tag:
            return None

        title = link_tag.get_text(strip=True)
        job_url = link_tag.get("href", "")
        if job_url.startswith("/"):
            job_url = f"https://careerviet.vn{job_url}"
        job_url = url or job_url

        # Extract ID from URL like ky-su-co-khi.35C87A3E.html
        m = re.search(r"\.([A-Za-z0-9]+)\.html", job_url)
        j_id = m.group(1) if m else str(abs(hash(job_url)))[:10]

        company_el = card.select_one("a.company-name, p.company-name, div.caption a.company")
        company_name = company_el.get_text(strip=True) if company_el else "Unknown Company"

        salary_el = card.select_one("div.salary, span.salary, p.salary")
        salary_raw = salary_el.get_text(strip=True) if salary_el else "Thương lượng"
        salary_info = parse_salary_text(salary_raw)

        loc_el = card.select_one("div.location, span.location, p.location")
        locations = [loc_el.get_text(strip=True)] if loc_el else ["Vietnam"]

        # Date
        date_el = card.select_one("time, div.time, span.time")
        posted_date = date_el.get_text(strip=True) if date_el else None

        return JobPosting(
            id=f"careerviet:{j_id}",
            source="careerviet",
            original_id=j_id,
            url=job_url,
            title=title,
            company_name=company_name,
            locations=locations,
            salary=salary_info,
            posted_date=posted_date,
            description_text=f"{title} tại {company_name}",
        )

    def _parse_detail(self, soup: BeautifulSoup, url: str) -> Optional[JobPosting]:
        title_el = soup.select_one("h1.title, h1.job-title")
        if not title_el:
            return None
        title = title_el.get_text(strip=True)

        company_el = soup.select_one("a.employer, a.employer-name, a.company-name, div.company-name")
        company_name = company_el.get_text(strip=True) if company_el else "Unknown Company"

        m = re.search(r"\.([A-Za-z0-9]+)\.html", url)
        j_id = m.group(1) if m else str(abs(hash(url)))[:10]

        salary_el = soup.select_one("div.detail-salary, span.salary")
        salary_raw = salary_el.get_text(strip=True) if salary_el else "Thương lượng"
        salary_info = parse_salary_text(salary_raw)

        loc_el = soup.select_one("div.map, div.location")
        locations = [loc_el.get_text(strip=True)] if loc_el else ["Vietnam"]

        desc_el = soup.select_one("div.job-description, div.detail-row")
        desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

        return JobPosting(
            id=f"careerviet:{j_id}",
            source="careerviet",
            original_id=j_id,
            url=url,
            title=title,
            company_name=company_name,
            locations=locations,
            salary=salary_info,
            description_text=desc_text,
        )
