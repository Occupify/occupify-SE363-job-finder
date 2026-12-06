from typing import Optional, Dict, Any, Union, List
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html


def _extract_str(value: Any) -> str:
    """Safely extract a display string from a str, dict, or primitive value."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("formattedName", "name", "title", "label", "code"):
            v = value.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    return str(value).strip()


def _extract_locations(raw_data: Dict[str, Any]) -> List[str]:
    """Safely extract deduplicated location strings from Glints job payloads."""
    locations: List[str] = []

    def _add(val: Any) -> None:
        text = _extract_str(val)
        if text and text not in locations:
            locations.append(text)

    _add(raw_data.get("city"))

    loc = raw_data.get("location")
    if isinstance(loc, dict):
        _add(loc)
        for parent in loc.get("parents") or []:
            if isinstance(parent, dict):
                _add(parent)
    else:
        _add(loc)

    country = _extract_str(raw_data.get("country")) or _extract_str(raw_data.get("countryCode"))
    if country:
        _add(country)

    return locations or ["Vietnam"]


def _parse_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class GlintsParser(BaseParser):
    """Parses Glints job dictionaries extracted from Next.js __NEXT_DATA__ JSON."""

    def parse(self, raw_data: Union[Dict[str, Any], str], url: str = "") -> Optional[JobPosting]:
        if not isinstance(raw_data, dict):
            return None

        j_id = _extract_str(raw_data.get("id"))
        if not j_id:
            return None

        title = _extract_str(raw_data.get("title"))
        raw_company = raw_data.get("company")
        if isinstance(raw_company, dict):
            company_name = _extract_str(raw_company.get("name")) or "Unknown Company"
            company_logo = raw_company.get("logo") if isinstance(raw_company.get("logo"), str) else None
        else:
            company_name = _extract_str(raw_company) or "Unknown Company"
            company_logo = None

        # Location
        locations = _extract_locations(raw_data)

        # Salary
        salaries = raw_data.get("salaries") or []
        salary_info = SalaryInfo(is_negotiable=True)
        if isinstance(salaries, dict):
            salaries = [salaries]
        if isinstance(salaries, list):
            for s0 in salaries:
                if not isinstance(s0, dict):
                    continue
                min_amt = _parse_float(s0.get("minAmount"))
                max_amt = _parse_float(s0.get("maxAmount"))
                currency = _extract_str(s0.get("CurrencyCode") or s0.get("currencyCode")) or "VND"
                if min_amt or max_amt:
                    if min_amt and max_amt:
                        raw_str = f"{min_amt:,.0f} - {max_amt:,.0f} {currency}"
                    else:
                        amt = min_amt if min_amt is not None else max_amt
                        raw_str = f"{amt:,.0f} {currency}"
                    salary_info = SalaryInfo(
                        raw=raw_str,
                        currency=currency,
                        min_value=min_amt,
                        max_value=max_amt,
                        is_negotiable=False,
                    )
                    break

        # Skills
        skills: List[str] = []
        raw_skills = raw_data.get("skills") or []
        if isinstance(raw_skills, list):
            for sk in raw_skills:
                sk_name = _extract_str(sk)
                if sk_name and sk_name not in skills:
                    skills.append(sk_name)

        # Description
        desc_raw = raw_data.get("description") or ""
        if not isinstance(desc_raw, str):
            desc_raw = str(desc_raw)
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
