import re
import json
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.models.role_matcher import RoleClassifier
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text

logger = logging.getLogger(__name__)


class IndeedParser(BaseParser):
    def __init__(self):
        self.role_classifier = RoleClassifier()

    def parse(self, raw_html: str, url: str = "") -> Optional[JobPosting]:
        if not raw_html or not raw_html.strip():
            return None

        # Look for window._initialData JSON using robust balanced brace parsing
        initial_data: Dict[str, Any] = {}
        prefix = "window._initialData"
        idx = raw_html.find(prefix)
        if idx != -1:
            brace_idx = raw_html.find("{", idx)
            if brace_idx != -1:
                try:
                    initial_data, _ = json.JSONDecoder().raw_decode(raw_html, brace_idx)
                except Exception as e:
                    logger.warning(f"Failed to raw_decode Indeed _initialData: {e}")

        # Try to extract autoOpenTwoPaneViewjobResponse
        vj_resp = initial_data.get("autoOpenTwoPaneViewjobResponse", {})
        body = vj_resp.get("body", {}) if isinstance(vj_resp, dict) else {}

        # Extract Job Key / ID
        job_key = body.get("jobKey") or ""
        if not job_key:
            # Try to get from url
            jk_m = re.search(r"[?&]vjk=([a-zA-Z0-9]+)", url) or re.search(r"[?&]jk=([a-zA-Z0-9]+)", url)
            if jk_m:
                job_key = jk_m.group(1)
            else:
                job_key = str(hash(url))

        # Title
        title = body.get("jobTitle") or ""
        if not title:
            # Fallback from soup
            soup = BeautifulSoup(raw_html, "html.parser")
            h1 = soup.select_one("h1, [data-testid='jobsearch-JobInfoHeader-title']")
            title = h1.get_text(strip=True) if h1 else "Software Job"

        # Company
        company_name = ""
        company_logo: Optional[str] = None
        header_model = (
            body.get("jobInfoWrapperModel", {})
            .get("jobInfoModel", {})
            .get("jobInfoHeaderModel", {})
        )
        if header_model:
            company_name = header_model.get("companyName") or ""
            company_logo = header_model.get("companyLogoUrl") or None
        if not company_name:
            company_name = body.get("companyName") or ""

        # Location
        locations: List[str] = []
        loc = body.get("jobLocation") or body.get("formattedLocation") or ""
        if loc:
            locations.append(str(loc))

        # Description
        info_model = body.get("jobInfoWrapperModel", {}).get("jobInfoModel", {})
        sanitized_html = info_model.get("sanitizedJobDescription") or ""
        desc_text = clean_html(sanitized_html) if sanitized_html else ""

        # Expired / Closed Status
        is_closed = False
        if info_model.get("showExpiredHeader") or info_model.get("expiredJobMetadataModel"):
            is_closed = True

        # Posted date
        posted_date: Optional[str] = None
        date_pub = body.get("datePublished")
        if date_pub:
            if isinstance(date_pub, (int, float)):
                # epoch timestamp in ms or s
                ts = date_pub / 1000.0 if date_pub > 1e11 else date_pub
                posted_date = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
            else:
                posted_date = str(date_pub)

        # Salary
        salary = SalaryInfo()
        sal_model = body.get("salaryInfoModel") or body.get("salaryGuideModel") or {}
        if isinstance(sal_model, dict) and sal_model.get("salaryText"):
            salary = parse_salary_text(sal_model.get("salaryText"))
        elif isinstance(sal_model, dict) and sal_model.get("estimatedSalaryText"):
            salary = parse_salary_text(sal_model.get("estimatedSalaryText"))

        # Skills & Attributes
        skills: List[str] = []
        cat_attrs = body.get("categorizedAttributesModel", {})
        if isinstance(cat_attrs, dict):
            for attr_group in cat_attrs.get("attributes", []):
                if isinstance(attr_group, dict) and attr_group.get("label"):
                    skills.append(attr_group.get("label"))

        role_category = self.role_classifier.classify(title, skills)

        return JobPosting(
            id=f"indeed:{job_key}",
            source="indeed",
            original_id=str(job_key),
            url=url,
            title=title.strip(),
            company_name=company_name.strip() or "Nhà Tuyển Dụng Indeed",
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=None,
            employment_type="FULL_TIME",
            experience=None,
            role_category=role_category,
            description_text=desc_text,
            description_html=sanitized_html if sanitized_html else None,
            requirements_text=None,
            benefits=[],
            posted_date=posted_date,
            expired_date=None,
            is_closed=is_closed,
        )
