import json
import re
from typing import Optional, Union, Dict, Any, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


def _extract_jsonld_locations(raw_loc: Any) -> List[str]:
    """Extracts deduplicated location strings from Schema.org JobPosting.jobLocation."""
    locations: List[str] = []
    items = raw_loc if isinstance(raw_loc, list) else ([raw_loc] if raw_loc else [])
    for item in items:
        if isinstance(item, str):
            val = item.strip()
            if val and val not in locations:
                locations.append(val)
        elif isinstance(item, dict):
            addr = item.get("address")
            parts: List[str] = []
            if isinstance(addr, dict):
                for key in ("addressLocality", "addressRegion"):
                    val = str(addr.get(key) or "").strip()
                    if val and val not in parts:
                        parts.append(val)
                if not parts and addr.get("name"):
                    parts.append(str(addr["name"]).strip())
            elif isinstance(addr, str) and addr.strip():
                parts.append(addr.strip())
            if not parts and item.get("name"):
                parts.append(str(item["name"]).strip())
            loc_str = ", ".join(parts)
            if loc_str and loc_str not in locations:
                locations.append(loc_str)
    return locations


class JobsGOParser(BaseParser):
    """Parses JobsGO detail pages, prioritizing Schema.org JSON-LD with HTML fallback."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
        soup = None
        if isinstance(raw_data, dict):
            # Already parsed dict
            data = raw_data
        else:
            soup = BeautifulSoup(raw_data, "html.parser")
            data = None
            for s in soup.find_all("script", type="application/ld+json"):
                try:
                    if not s.string:
                        continue
                    parsed = json.loads(s.string)
                    if isinstance(parsed, dict) and parsed.get("@type") == "JobPosting":
                        data = parsed
                        break
                    elif isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                                data = item
                                break
                        if data:
                            break
                except Exception:
                    continue

        # Extract ID from URL
        m = re.search(r"-(\d+)\.html", url)
        job_id = m.group(1) if m else str(abs(hash(url)))[:10]

        if data:
            title = data.get("title", "")
            company_data = data.get("hiringOrganization", {})
            company_name = company_data.get("name", "JobsGO Employer") if isinstance(company_data, dict) else str(company_data)

            salary_data = data.get("baseSalary", {})
            salary_min = None
            salary_max = None
            currency = "VND"
            if isinstance(salary_data, dict):
                salary_min = salary_data.get("minValue")
                salary_max = salary_data.get("maxValue")
                currency = salary_data.get("currency", "VND")
            
            salary = SalaryInfo(
                min_value=float(salary_min) if salary_min else None,
                max_value=float(salary_max) if salary_max else None,
                currency=currency,
                is_negotiable=(salary_min is None and salary_max is None),
            )

            desc = clean_html(str(data.get("description", "")))
            resp = clean_html(str(data.get("responsibilities", "")))
            exp = str(data.get("experienceRequirements", ""))

            parts = [desc]
            if resp and resp not in desc:
                parts.append(f"Mô tả chi tiết:\n{resp}")
            if exp:
                parts.append(f"Kinh nghiệm yêu cầu: {exp}")

            locations = _extract_jsonld_locations(data.get("jobLocation"))
            expired_date = str(data["validThrough"]).strip() if data.get("validThrough") else None
            posted_date = str(data["datePosted"]).strip() if data.get("datePosted") else None

            return JobPosting(
                id=f"jobsgo:{job_id}",
                source="jobsgo",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                locations=locations,
                salary=salary,
                posted_date=posted_date,
                expired_date=expired_date,
                description_text="\n\n".join(filter(None, parts)),
            )

        if not soup:
            return None

        # Fallback to HTML selectors
        title_el = soup.select_one("h1")
        if not title_el:
            return None
        title = title_el.get_text(strip=True)

        company_el = soup.select_one("div.company-name, h2.media-heading, a[href*='/brand/']")
        company_name = company_el.get_text(strip=True) if company_el else "JobsGO Employer"

        loc_el = soup.select_one("div.location, span.location, .job-location, .address, a[href*='viec-lam-tai'], .place")
        locations = [loc_el.get_text(" ", strip=True)] if loc_el and loc_el.get_text(strip=True) else []

        desc_el = soup.select_one("div.job-detail, div.job-description, div.content-tab")
        desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

        return JobPosting(
            id=f"jobsgo:{job_id}",
            source="jobsgo",
            original_id=job_id,
            url=url,
            title=title,
            company_name=company_name,
            locations=locations,
            salary=parse_salary_text("Thương lượng"),
            description_text=desc_text,
        )
