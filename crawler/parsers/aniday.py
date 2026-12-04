import hashlib
import json
import re
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup, Tag

from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class AnidayParser(BaseParser):
    """Parses Aniday (aniday.com) listing cards and detail pages (JSON-LD JobPosting)."""

    BASE_URL = "https://aniday.com"

    def parse(
        self,
        raw_input: Union[dict[str, Any], str, BeautifulSoup, Tag],
        url: str = "",
        card_skills: Optional[List[str]] = None,
        fallback_id: Optional[str] = None,
    ) -> Optional[JobPosting]:
        if isinstance(raw_input, dict):
            return self._parse_json_ld(raw_input, url=url, card_skills=card_skills, fallback_id=fallback_id)

        if isinstance(raw_input, (BeautifulSoup, Tag)):
            soup = raw_input
        elif isinstance(raw_input, str) and raw_input.strip():
            soup = BeautifulSoup(raw_input, "html.parser")
        else:
            return None

        # Check for JSON-LD JobPosting on detail pages first
        for script in soup.select('script[type="application/ld+json"]'):
            text = (script.string or script.get_text() or "").strip()
            if '"JobPosting"' not in text and "'JobPosting'" not in text:
                continue
            try:
                data = json.loads(text, strict=False)
            except (ValueError, TypeError):
                continue
            if isinstance(data, list):
                data = next(
                    (item for item in data if isinstance(item, dict) and item.get("@type") == "JobPosting"),
                    None,
                )
            if isinstance(data, dict) and data.get("@type") == "JobPosting":
                return self._parse_json_ld(data, url=url, card_skills=card_skills, fallback_id=fallback_id)

        # Fallback: parse listing card
        card = soup.select_one("div.job-item-card") if not (
            isinstance(soup, Tag) and "job-item-card" in (soup.get("class") or [])
        ) else soup
        if card is not None:
            return self._parse_card(card, url=url)

        return None

    def _extract_id(self, job_url: str) -> str:
        m = re.search(r"-(\d+)(?:[/?#]|$)", job_url)
        if m:
            return m.group(1)
        return hashlib.md5(job_url.encode("utf-8")).hexdigest()[:12]

    def _parse_card(self, card: Tag, url: str = "") -> Optional[JobPosting]:
        link_tag = card.select_one("a.job-item-card__detail[href]")
        if not link_tag:
            return None

        job_url = (url or link_tag.get("href", "") or "").strip()
        if job_url.startswith("/"):
            job_url = f"{self.BASE_URL}{job_url}"
        if not job_url.startswith("http"):
            return None

        title_el = card.select_one("h2.job-item-card__title-name") or card.select_one("h2")
        title = title_el.get_text(" ", strip=True) if title_el else ""
        if not title:
            return None

        original_id = self._extract_id(job_url)

        salary_el = card.select_one("div.job-item-card__salary")
        salary_raw = salary_el.get_text(" ", strip=True) if salary_el else "Negotiable"
        salary_info: SalaryInfo = parse_salary_text(salary_raw)

        skills: List[str] = []
        for tag in card.select("div.job-item-card__tags .tag"):
            txt = tag.get_text(" ", strip=True)
            if txt and txt not in skills:
                skills.append(txt)

        recruiter_el = card.select_one("a.job-item-card__recruiter-info h3")
        company_name = (
            recruiter_el.get_text(" ", strip=True)
            if recruiter_el and recruiter_el.get_text(" ", strip=True).lower() != "recruiter"
            else "Aniday Client"
        )

        return JobPosting(
            id=f"aniday:{original_id}",
            source="aniday",
            original_id=original_id,
            url=job_url,
            title=title,
            company_name=company_name,
            locations=["Vietnam"],
            salary=salary_info,
            skills=skills,
            description_text=f"{title} ({', '.join(skills)})" if skills else title,
        )

    def _parse_json_ld(
        self,
        data: dict[str, Any],
        url: str = "",
        card_skills: Optional[List[str]] = None,
        fallback_id: Optional[str] = None,
    ) -> Optional[JobPosting]:
        title = (data.get("title") or "").strip()
        job_url = (url or data.get("url") or "").strip()
        if not title or not job_url.startswith("http"):
            return None

        url_id_match = re.search(r"-(\d+)(?:[/?#]|$)", job_url)
        if fallback_id:
            original_id = str(fallback_id).strip()
        elif url_id_match:
            original_id = url_id_match.group(1)
        else:
            ident = data.get("identifier")
            if isinstance(ident, dict) and ident.get("value"):
                original_id = str(ident["value"]).strip()
            else:
                original_id = self._extract_id(job_url)

        org = data.get("hiringOrganization") or {}
        if isinstance(org, dict):
            company_name = (org.get("name") or "").strip() or "Aniday Client"
            company_logo = (org.get("logo") or "").strip() or None
        else:
            company_name = str(org).strip() or "Aniday Client"
            company_logo = None

        locations: List[str] = []
        job_loc = data.get("jobLocation")
        loc_items = job_loc if isinstance(job_loc, list) else ([job_loc] if job_loc else [])
        for loc in loc_items:
            if not isinstance(loc, dict):
                continue
            addr = loc.get("address") or {}
            if isinstance(addr, dict):
                city = (addr.get("addressLocality") or addr.get("addressRegion") or "").strip()
                if city and city not in locations:
                    locations.append(city)
        if not locations:
            locations = ["Vietnam"]

        salary_info = SalaryInfo(raw="Negotiable", currency="USD", is_negotiable=True)
        base_sal = data.get("baseSalary")
        if isinstance(base_sal, dict):
            currency = (base_sal.get("currency") or "USD").strip()
            val = base_sal.get("value") or {}
            if isinstance(val, dict):
                min_v = val.get("minValue")
                max_v = val.get("maxValue")
                try:
                    min_f = float(min_v) if min_v not in (None, "", 0, "0") else None
                    max_f = float(max_v) if max_v not in (None, "", 0, "0") else None
                except (TypeError, ValueError):
                    min_f, max_f = None, None
                if min_f is not None or max_f is not None:
                    raw_str = f"{min_f or ''} - {max_f or ''} {currency}".strip(" -")
                    salary_info = SalaryInfo(
                        raw=raw_str,
                        currency=currency,
                        min_value=min_f,
                        max_value=max_f,
                        is_negotiable=False,
                    )

        skills: List[str] = list(card_skills or [])
        raw_skills = data.get("skills")
        if isinstance(raw_skills, str):
            for sk in re.split(r"[,;\n]", raw_skills):
                sk_clean = sk.strip()
                if sk_clean and sk_clean not in skills and len(sk_clean) <= 50:
                    skills.append(sk_clean)
        elif isinstance(raw_skills, list):
            for sk in raw_skills:
                sk_clean = str(sk).strip()
                if sk_clean and sk_clean not in skills:
                    skills.append(sk_clean)

        desc_raw = data.get("description") or ""
        description_text = clean_html(desc_raw) if "<" in desc_raw else desc_raw.strip()
        if not description_text:
            description_text = f"{title} at {company_name}"

        qual_raw = data.get("qualifications")
        requirements_text = (
            clean_html(str(qual_raw)) if qual_raw else None
        )

        emp_type = data.get("employmentType")
        if isinstance(emp_type, list):
            employment_type = ", ".join(str(x) for x in emp_type if x)
        else:
            employment_type = str(emp_type).strip() if emp_type else None

        posted_date = (str(data.get("datePosted")).strip() if data.get("datePosted") else None)
        expired_date = (str(data.get("validThrough")).strip() if data.get("validThrough") else None)

        return JobPosting(
            id=f"aniday:{original_id}",
            source="aniday",
            original_id=original_id,
            url=job_url,
            title=title,
            company_name=company_name,
            company_logo=company_logo,
            locations=locations,
            salary=salary_info,
            skills=skills,
            employment_type=employment_type,
            description_text=description_text,
            requirements_text=requirements_text,
            posted_date=posted_date,
            expired_date=expired_date,
        )
