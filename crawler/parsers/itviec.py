import json
import re
from typing import Optional, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class ITviecParser(BaseParser):
    def parse(self, raw_html: str, url: str = "") -> Optional[JobPosting]:
        if not raw_html or not raw_html.strip():
            return None

        soup = BeautifulSoup(raw_html, "html.parser")

        # Extract Job ID from URL or page
        # e.g., https://itviec.com/it-jobs/database-expert-oracle-mongodb-sql-elca-1708 -> 1708
        id_match = re.search(r"-(\d{3,6})(?:\?|$)", url)
        job_id = id_match.group(1) if id_match else ""
        if not job_id:
            # Fallback to slug from URL
            slug_match = re.search(r"/it-jobs/([^/?]+)", url)
            job_id = slug_match.group(1) if slug_match else str(hash(url))

        # Try to parse Schema.org JSON-LD
        ld_data = None
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "{}")
                if isinstance(data, dict) and data.get("@type") == "JobPosting":
                    ld_data = data
                    break
            except Exception:
                continue

        # Extract Title
        title = ""
        if ld_data and ld_data.get("title"):
            title = ld_data["title"]
        else:
            h1 = soup.find("h1")
            title = h1.get_text(strip=True) if h1 else "IT Job"

        # Extract Company
        company_name = ""
        company_logo = None
        if ld_data and isinstance(ld_data.get("hiringOrganization"), dict):
            org = ld_data["hiringOrganization"]
            company_name = org.get("name") or ""
            company_logo = org.get("logo") or None
        if not company_name:
            comp_elem = soup.find("a", href=re.compile(r"/companies/")) or soup.find("div", class_=re.compile("employer"))
            if comp_elem:
                company_name = comp_elem.get_text(strip=True)

        # Extract Locations
        locations: List[str] = []
        if ld_data and ld_data.get("jobLocation"):
            raw_locs = ld_data["jobLocation"]
            if isinstance(raw_locs, list):
                for place in raw_locs:
                    addr = place.get("address", {}) if isinstance(place, dict) else {}
                    parts = [
                        addr.get("streetAddress"),
                        addr.get("addressLocality"),
                        addr.get("addressRegion"),
                    ]
                    loc_str = ", ".join(p for p in parts if p)
                    if loc_str and loc_str not in locations:
                        locations.append(loc_str)
        if not locations:
            # Fallback from DOM
            loc_divs = soup.find_all(string=re.compile(r"Hồ Chí Minh|Hà Nội|Đà Nẵng|Remote|Hybrid", re.I))
            for l in loc_divs[:2]:
                text = l.strip()
                if 2 < len(text) < 50 and text not in locations:
                    locations.append(text)

        # Extract Salary
        salary = SalaryInfo()
        if ld_data and ld_data.get("baseSalary"):
            bs = ld_data["baseSalary"]
            val_obj = bs.get("value", {}) if isinstance(bs, dict) else {}
            curr = bs.get("currency") or "USD"
            if isinstance(val_obj, dict):
                raw_val = str(val_obj.get("value") or "")
                salary = parse_salary_text(f"{raw_val} {curr}")
            else:
                salary = parse_salary_text(str(val_obj))
        else:
            salary_elem = soup.find(class_=re.compile(r"salary"))
            if salary_elem:
                salary = parse_salary_text(salary_elem.get_text(strip=True))

        # Extract Skills
        skills: List[str] = []
        if ld_data and ld_data.get("skills"):
            raw_skills = ld_data["skills"]
            if isinstance(raw_skills, str):
                skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
            elif isinstance(raw_skills, list):
                skills = [str(s).strip() for s in raw_skills if str(s).strip()]
        if not skills:
            tag_elems = soup.find_all("a", href=re.compile(r"/it-jobs/.*\?click_source=Skill"))
            skills = [t.get_text(strip=True) for t in tag_elems if t.get_text(strip=True)]

        # Descriptions & Requirements
        desc_html = ""
        desc_text = ""
        if ld_data and ld_data.get("description"):
            desc_html = ld_data["description"]
            desc_text = clean_html(desc_html)
        else:
            desc_container = soup.find("div", class_=re.compile("job-details__paragraph|job-description"))
            if desc_container:
                desc_html = str(desc_container)
                desc_text = clean_html(desc_html)

        # Benefits
        benefits: List[str] = []
        if ld_data and ld_data.get("jobBenefits"):
            raw_b = ld_data["jobBenefits"]
            if isinstance(raw_b, list):
                benefits = [str(b).strip() for b in raw_b if str(b).strip()]
            elif isinstance(raw_b, str):
                benefits = [b.strip() for b in raw_b.split("\n") if b.strip()]
        if not benefits:
            benefit_elems = soup.find_all("div", class_=re.compile(r"benefit-item|reason-item"))
            benefits = [b.get_text(strip=True) for b in benefit_elems if b.get_text(strip=True)]

        posted_date = ld_data.get("datePosted") if ld_data else None
        expired_date = ld_data.get("validThrough") if ld_data else None
        employment_type = ld_data.get("employmentType") if ld_data else "FULL_TIME"

        # Check DOM closed indicators
        is_closed = False
        body_text = soup.get_text().lower()
        if any(
            phrase in body_text
            for phrase in [
                "hết hạn nộp hồ sơ",
                "không còn nhận hồ sơ",
                "công việc đã đóng",
                "this job is no longer available",
            ]
        ):
            is_closed = True

        from crawler.models.role_matcher import RoleClassifier
        role_classifier = RoleClassifier()
        role_category = role_classifier.classify(title, skills)

        return JobPosting(
            id=f"itviec:{job_id}",
            source="itviec",
            original_id=job_id,
            url=url,
            title=title.strip(),
            company_name=company_name.strip(),
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=None,
            employment_type=employment_type,
            experience=None,
            role_category=role_category,
            description_text=desc_text,
            description_html=desc_html,
            requirements_text=None,
            benefits=benefits,
            posted_date=str(posted_date) if posted_date else None,
            expired_date=str(expired_date) if expired_date else None,
            is_closed=is_closed,
        )
