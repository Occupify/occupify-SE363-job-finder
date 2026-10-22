import json
import re
from typing import Optional, Union, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class OneTwoThreeJobParser(BaseParser):
    """Parses 123job.vn job detail HTML using Schema.org JSON-LD with HTML fallback."""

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

        # Extract ID from end of URL slug
        m = re.search(r"-([a-zA-Z0-9]+)(?:\?|$)", url)
        job_id = m.group(1) if m else str(abs(hash(url)))[:10]

        if data:
            title = data.get("title", "")
            org = data.get("hiringOrganization", {})
            company_name = org.get("name", "123job Employer") if isinstance(org, dict) else str(org)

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

            parts = [desc]
            if resp and resp not in desc:
                parts.append(f"Mô tả chi tiết:\n{resp}")

            return JobPosting(
                id=f"123job:{job_id}",
                source="123job",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                salary=salary,
                description_text="\n\n".join(filter(None, parts)) or f"{title} tại {company_name}",
            )

        if soup:
            title_el = soup.select_one("h1")
            if not title_el:
                return None
            title = title_el.get_text(strip=True)

            company_el = soup.select_one("a.company-name, div.company-name, .company")
            company_name = company_el.get_text(strip=True) if company_el else "123job Employer"

            salary_el = soup.select_one("span.salary, div.salary, .item-salary")
            salary_raw = salary_el.get_text(strip=True) if salary_el else "Thương lượng"

            desc_el = soup.select_one("div.job-detail, div.job-description, .content-box")
            desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

            return JobPosting(
                id=f"123job:{job_id}",
                source="123job",
                original_id=job_id,
                url=url,
                title=title,
                company_name=company_name,
                salary=parse_salary_text(salary_raw),
                description_text=desc_text,
            )

        return None
