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


class Vieclam24hParser(BaseParser):
    """Parses Vieclam24h job detail pages using Schema.org JSON-LD with HTML fallback."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
        data = None
        soup = None

        if isinstance(raw_data, dict):
            data = raw_data
        else:
            soup = BeautifulSoup(raw_data, "html.parser")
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

        m = re.search(r"id(\d+)\.html", url)
        job_id = m.group(1) if m else str(abs(hash(url)))[:10]

        if data:
            title = data.get("title", "")
            org = data.get("hiringOrganization", {})
            company_name = org.get("name", "Vieclam24h Employer") if isinstance(org, dict) else str(org)

            # Salary extraction
            base_sal = data.get("baseSalary", {})
            min_val = None
            max_val = None
            currency = "VND"
            if isinstance(base_sal, dict):
                currency = base_sal.get("currency", "VND")
                val_obj = base_sal.get("value", {})
                if isinstance(val_obj, dict):
                    min_val = val_obj.get("minValue")
                    max_val = val_obj.get("maxValue")
                else:
                    min_val = base_sal.get("minValue")
                    max_val = base_sal.get("maxValue")

            salary = SalaryInfo(
                min_value=float(min_val) if min_val else None,
                max_value=float(max_val) if max_val else None,
                currency=currency,
                is_negotiable=(min_val is None and max_val is None),
            )

            desc = clean_html(str(data.get("description", "")))
            resp = clean_html(str(data.get("responsibilities", "")))
            skills_raw = data.get("skills", [])
            skills = [s if isinstance(s, str) else s.get("name", "") for s in skills_raw] if isinstance(skills_raw, list) else []

            parts = [desc]
            if resp and resp not in desc:
                parts.append(f"Mô tả chi tiết:\n{resp}")

            locations = _extract_jsonld_locations(data.get("jobLocation"))
            expired_date = str(data["validThrough"]).strip() if data.get("validThrough") else None
            posted_date = str(data["datePosted"]).strip() if data.get("datePosted") else None

            return JobPosting(
                id=f"vieclam24h:{job_id}",
                source="vieclam24h",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                locations=locations,
                salary=salary,
                skills=[s for s in skills if s],
                posted_date=posted_date,
                expired_date=expired_date,
                description_text="\n\n".join(filter(None, parts)) or f"{title} tại {company_name}",
            )

        if soup:
            title_el = soup.select_one("h1")
            if not title_el:
                return None
            title = title_el.get_text(strip=True)

            company_el = soup.select_one("a[href*='/nha-tuyen-dung/'], div.company-name, h2")
            company_name = company_el.get_text(strip=True) if company_el else "Vieclam24h Employer"

            loc_el = soup.select_one("div.location, span.location, .job-location, .address, a[href*='tinh-thanh']")
            locations = [loc_el.get_text(" ", strip=True)] if loc_el and loc_el.get_text(strip=True) else []

            salary_el = soup.select_one("p.salary, span.salary, div.salary")
            salary_raw = salary_el.get_text(strip=True) if salary_el else "Thương lượng"

            desc_el = soup.select_one("div.job-detail, div.description")
            desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

            return JobPosting(
                id=f"vieclam24h:{job_id}",
                source="vieclam24h",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                locations=locations,
                salary=parse_salary_text(salary_raw),
                description_text=desc_text,
            )

        return None
