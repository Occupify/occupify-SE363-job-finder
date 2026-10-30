from typing import Optional, Dict, Any, Union
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html


class GlintsParser(BaseParser):
    """Parses Glints job dictionaries extracted from Next.js __NEXT_DATA__ JSON."""

    def parse(self, raw_data: Union[Dict[str, Any], str], url: str = "") -> Optional[JobPosting]:
        if not isinstance(raw_data, dict):
            return None

        j_id = str(raw_data.get("id", "")).strip()
        if not j_id:
            return None

        title = str(raw_data.get("title", "")).strip()
        company = raw_data.get("company", {}) or {}
        company_name = str(company.get("name", "")).strip() or "Unknown Company"
        company_logo = company.get("logo")

        # Location
        city = raw_data.get("city", "")
        country = raw_data.get("countryCode", "VN")
        locations = [l.strip() for l in [city, country] if l and l.strip()]
        if not locations:
            locations = ["Vietnam"]

        # Salary
        salaries = raw_data.get("salaries") or []
        salary_info = SalaryInfo(is_negotiable=True)
        if salaries and isinstance(salaries, list):
            s0 = salaries[0]
            min_amt = s0.get("minAmount")
            max_amt = s0.get("maxAmount")
            currency = s0.get("CurrencyCode", "VND")
            if min_amt or max_amt:
                raw_str = f"{min_amt:,} - {max_amt:,} {currency}" if (min_amt and max_amt) else f"{min_amt or max_amt:,} {currency}"
                salary_info = SalaryInfo(
                    raw=raw_str,
                    currency=currency,
                    min_value=float(min_amt) if min_amt else None,
                    max_value=float(max_amt) if max_amt else None,
                    is_negotiable=False,
                )

        # Skills
        skills = []
        for sk in raw_data.get("skills") or []:
            if isinstance(sk, dict) and sk.get("name"):
                skills.append(str(sk.get("name")).strip())

        # Description
        desc_raw = raw_data.get("description") or ""
        desc_text = clean_html(desc_raw)

        job_url = url or f"https://glints.com/vn/opportunities/jobs/{j_id}"

        return JobPosting(
            id=f"glints:{j_id}",
            source="glints",
            original_id=j_id,
            url=job_url,
            title=title,
            company_name=company_name,
            company_logo=company_logo,
            locations=locations,
            salary=salary_info,
            skills=skills,
            description_text=desc_text,
            description_html=desc_raw,
            posted_date=raw_data.get("createdAt"),
            expired_date=raw_data.get("closedAt"),
            is_closed=bool(raw_data.get("isClosed", False)),
        )
