import re
from typing import Optional, Union, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class TopDevParser(BaseParser):
    """Parses TopDev job detail API JSON or search card."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
        if isinstance(raw_data, dict):
            j_id = str(raw_data.get("id") or raw_data.get("owned_id", ""))
            if not j_id:
                return None
            title = str(raw_data.get("title", "IT Specialist"))
            company = raw_data.get("company", {})
            company_name = company.get("display_name") or company.get("name") or "TopDev Employer"
            salary_raw = raw_data.get("salary", {}).get("value") or "Thương lượng"
            
            raw_skills = raw_data.get("skills", [])
            skills = []
            for s in raw_skills:
                if isinstance(s, dict):
                    skills.append(s.get("name_en") or s.get("name_vi") or s.get("name") or "")
                else:
                    skills.append(str(s))
            skills = [s for s in skills if s]

            resp = clean_html(str(raw_data.get("responsibilities_original") or ""))
            req = clean_html(str(raw_data.get("requirements_original") or ""))
            bene = clean_html(str(raw_data.get("benefits_original") or ""))

            parts = []
            if resp:
                parts.append(f"Mô tả công việc:\n{resp}")
            if req:
                parts.append(f"Yêu cầu:\n{req}")
            if bene:
                parts.append(f"Quyền lợi:\n{bene}")

            desc_text = "\n\n".join(parts) if parts else f"{title} tại {company_name}"

            return JobPosting(
                id=f"topdev:{j_id}",
                source="topdev",
                original_id=j_id,
                url=url or f"https://topdev.vn/detail-jobs/{j_id}",
                title=title,
                company_name=company_name,
                locations=[str(raw_data.get("address", "Vietnam"))],
                salary=parse_salary_text(salary_raw),
                skills=skills,
                description_text=desc_text,
            )

        soup = BeautifulSoup(raw_data, "html.parser")
        title_el = soup.select_one("h1, h2.title, a.job-title")
        if not title_el:
            return None
        title = title_el.get_text(strip=True)

        m = re.search(r"-(\d+)(?:\?|$)", url)
        j_id = m.group(1) if m else str(abs(hash(url)))[:10]

        company_el = soup.select_one("a.company-name, p.company, h2.company-name")
        company_name = company_el.get_text(strip=True) if company_el else "TopDev Employer"

        salary_el = soup.select_one("span.salary, p.salary, div.salary")
        salary_raw = salary_el.get_text(strip=True) if salary_el else "Thương lượng"

        skills = [s.get_text(strip=True) for s in soup.select("span.tag, a.tag, div.tag")]

        desc_el = soup.select_one("div.job-description, div.content-desc, div.description")
        desc_text = clean_html(str(desc_el)) if desc_el else f"{title} tại {company_name}"

        return JobPosting(
            id=f"topdev:{j_id}",
            source="topdev",
            original_id=j_id,
            url=url,
            title=title,
            company_name=company_name,
            salary=parse_salary_text(salary_raw),
            skills=skills,
            description_text=desc_text,
        )
