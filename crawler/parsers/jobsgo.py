import json
import re
from typing import Optional, Union, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class JobsGOParser(BaseParser):
    """Parses JobsGO detail pages, prioritizing Schema.org JSON-LD with HTML fallback."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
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

            return JobPosting(
                id=f"jobsgo:{job_id}",
                source="jobsgo",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                salary=salary,
                description_text="\n\n".join(filter(None, parts)),
            )

        # Fallback to HTML selectors
        title_el = soup.select_one("h1")
        if not title_el:
            return None
        title = title_el.get_text(strip=True)

        company_el = soup.select_one("div.company-name, h2.media-heading, a[href*='/brand/']")
        company_name = company_el.get_text(strip=True) if company_el else "JobsGO Employer"

        desc_el = soup.select_one("div.job-detail, div.job-description, div.content-tab")
        desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

        return JobPosting(
            id=f"jobsgo:{job_id}",
            source="jobsgo",
            original_id=job_id,
            url=url,
            title=title,
            company_name=company_name,
            salary=parse_salary_text("Thương lượng"),
            description_text=desc_text,
        )
