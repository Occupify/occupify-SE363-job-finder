import json
import re
import logging
from typing import Optional, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.models.role_matcher import RoleClassifier
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text

logger = logging.getLogger(__name__)

_ROBOT_CHALLENGE_MARKERS = (
    "xác nhận bạn không phải robot",
    "verify you are human",
    "just a moment",
    "g-recaptcha",
    "cf-challenge",
)


def is_robot_challenge(html: Optional[str]) -> bool:
    """Return True if HTML is a CAPTCHA / anti-bot challenge page."""
    if not html:
        return False
    lower = html.lower()
    return any(marker in lower for marker in _ROBOT_CHALLENGE_MARKERS)


class CareerLinkParser(BaseParser):
    def __init__(self):
        self.role_classifier = RoleClassifier()

    def parse(self, raw_html: str, url: str = "") -> Optional[JobPosting]:
        if not raw_html or not raw_html.strip():
            return None

        if is_robot_challenge(raw_html):
            logger.warning(f"[CareerLink] Robot/CAPTCHA challenge detected while parsing {url or '<inline html>'}")
            return None

        soup = BeautifulSoup(raw_html, "html.parser")

        # 1. Extract job ID from URL (e.g. /tim-viec-lam/.../3641437)
        job_id = ""
        m = re.search(r"/(\d{5,8})(?:\?|$)", url)
        if m:
            job_id = m.group(1)
        else:
            m_slug = re.search(r"/tim-viec-lam/([^/?]+)", url)
            job_id = m_slug.group(1) if m_slug else str(hash(url))

        # 2. Extract Schema.org JSON-LD
        ld_data = None
        for s in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(s.string or "{}")
                if isinstance(data, dict) and data.get("@type") == "JobPosting":
                    ld_data = data
                    break
            except Exception:
                continue

        # 3. Check for closed / expired recruitment status
        is_closed = False
        expired_date: Optional[str] = None
        posted_date: Optional[str] = None

        if ld_data:
            valid_through = ld_data.get("validThrough")
            if valid_through:
                expired_date = str(valid_through)
            date_posted = ld_data.get("datePosted")
            if date_posted:
                posted_date = str(date_posted)

        # DOM check for expired banners
        body_text = soup.get_text().lower()
        if any(
            phrase in body_text
            for phrase in [
                "tin tuyển dụng đã hết hạn",
                "việc làm này đã hết hạn",
                "hết hạn nộp hồ sơ",
                "đã đóng tuyển dụng",
            ]
        ):
            is_closed = True

        # 4. Extract Job Title
        title = ""
        if ld_data and ld_data.get("title"):
            title = ld_data["title"]
        else:
            h1 = soup.select_one("h1.job-title, h1")
            title = h1.get_text(strip=True) if h1 else "Job Position"

        # 5. Extract Company Information
        company_name = ""
        company_logo: Optional[str] = None
        if ld_data and isinstance(ld_data.get("hiringOrganization"), dict):
            org = ld_data["hiringOrganization"]
            company_name = org.get("name") or ""
            company_logo = org.get("logo") or None
        if not company_name:
            comp_elem = soup.select_one(".job-company-title, .company-name, .org-name")
            if comp_elem:
                company_name = comp_elem.get_text(strip=True)

        # 6. Extract Locations
        locations: List[str] = []
        if ld_data and ld_data.get("jobLocation"):
            raw_loc = ld_data["jobLocation"]
            if isinstance(raw_loc, list):
                for place in raw_loc:
                    addr = place.get("address", {}) if isinstance(place, dict) else {}
                    parts = [
                        addr.get("streetAddress"),
                        addr.get("addressLocality"),
                        addr.get("addressRegion"),
                    ]
                    loc_str = ", ".join(p for p in parts if p)
                    if loc_str and loc_str not in locations:
                        locations.append(loc_str)
            elif isinstance(raw_loc, dict):
                addr = raw_loc.get("address", {})
                loc_str = addr.get("addressRegion") or addr.get("addressLocality") or ""
                if loc_str:
                    locations.append(loc_str)

        # Fallback location from DOM summary items
        if not locations:
            for item in soup.select(".job-summary-item"):
                txt = item.get_text(strip=True)
                if any(city in txt for city in ["Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Bình Dương", "Đồng Nai"]):
                    locations.append(txt)
                    break

        # 7. Extract Salary
        salary = SalaryInfo()
        if ld_data and ld_data.get("baseSalary"):
            bs = ld_data["baseSalary"]
            val = bs.get("value", {}) if isinstance(bs, dict) else {}
            curr = bs.get("currency") or "VND"
            if isinstance(val, dict):
                min_v = val.get("minValue")
                max_v = val.get("maxValue")
                if min_v or max_v:
                    raw_txt = f"{min_v} - {max_v} {curr}"
                    salary = parse_salary_text(raw_txt)
                    if min_v:
                        salary.min_value = float(min_v)
                    if max_v:
                        salary.max_value = float(max_v)
                    salary.currency = curr
                    salary.is_negotiable = False
        if not salary.raw:
            for item in soup.select(".job-summary-item"):
                txt = item.get_text(strip=True)
                if any(k in txt.lower() for k in ["lương", "triệu", "usd", "thỏa thuận"]):
                    salary = parse_salary_text(txt)
                    break

        # 8. Description & Requirements
        desc_html = ""
        desc_text = ""
        if ld_data and ld_data.get("description"):
            desc_html = ld_data["description"]
            desc_text = clean_html(desc_html)
        else:
            body_elem = soup.select_one(".job-detail-body, .rich-text-content")
            if body_elem:
                desc_html = str(body_elem)
                desc_text = clean_html(desc_html)

        # Requirements
        req_text: Optional[str] = None
        req_elem = soup.select_one(".job-requirements, #job-requirements")
        if req_elem:
            req_text = clean_html(str(req_elem))

        # Skills & Role category
        skills: List[str] = []
        for tag in soup.select(".tag-item, .skill-tag, .badge-secondary"):
            t_txt = tag.get_text(strip=True)
            if t_txt and t_txt not in skills:
                skills.append(t_txt)

        # Categorize role
        role_category = self.role_classifier.classify(title, skills)

        return JobPosting(
            id=f"careerlink:{job_id}",
            source="careerlink",
            original_id=str(job_id),
            url=url,
            title=title.strip(),
            company_name=company_name.strip(),
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=None,
            employment_type="FULL_TIME",
            experience=None,
            role_category=role_category,
            description_text=desc_text,
            description_html=desc_html,
            requirements_text=req_text,
            benefits=[],
            posted_date=posted_date,
            expired_date=expired_date,
            is_closed=is_closed,
        )
