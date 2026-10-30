from typing import Optional, List
from crawler.models.job import JobPosting, SalaryInfo
from crawler.models.role_matcher import RoleClassifier
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class VietnamWorksParser(BaseParser):
    def __init__(self):
        self.role_classifier = RoleClassifier()

    def parse(self, raw_item: dict) -> Optional[JobPosting]:
        if not isinstance(raw_item, dict):
            return None

        job_id = str(raw_item.get("jobId") or "")
        if not job_id:
            return None

        title = raw_item.get("jobTitle") or ""
        company = raw_item.get("companyName") or raw_item.get("company") or ""
        company_logo = raw_item.get("companyLogo") or None

        # Build or get URL
        job_url = raw_item.get("jobUrl")
        if not job_url:
            alias = raw_item.get("alias") or "job"
            job_url = f"https://www.vietnamworks.com/{alias}-{job_id}-jv"

        # Extract locations
        locations: List[str] = []
        raw_locs = raw_item.get("workingLocations") or raw_item.get("locations") or []
        if isinstance(raw_locs, list):
            for loc in raw_locs:
                if isinstance(loc, dict):
                    loc_name = loc.get("cityName") or loc.get("city") or loc.get("locationName")
                    if loc_name and loc_name not in locations:
                        locations.append(loc_name)
                elif isinstance(loc, str) and loc not in locations:
                    locations.append(loc)
        address = raw_item.get("address")
        if address and address not in locations:
            locations.append(address)

        # Extract salary
        pretty_salary = raw_item.get("prettySalary") or ""
        salary_min = raw_item.get("salaryMin")
        salary_max = raw_item.get("salaryMax")
        currency = raw_item.get("salaryCurrency") or "VND"

        if salary_min or salary_max:
            salary = SalaryInfo(
                raw=pretty_salary or f"{salary_min or 0} - {salary_max or 0} {currency}",
                currency=currency,
                min_value=float(salary_min) if salary_min else None,
                max_value=float(salary_max) if salary_max else None,
                is_negotiable=False,
            )
        elif pretty_salary:
            salary = parse_salary_text(pretty_salary)
        else:
            salary = SalaryInfo(raw="Thương lượng", is_negotiable=True)

        # Extract skills
        skills: List[str] = []
        raw_skills = raw_item.get("skills") or []
        if isinstance(raw_skills, list):
            for s in raw_skills:
                if isinstance(s, dict):
                    skill_name = s.get("skillName")
                    if skill_name:
                        skills.append(skill_name)
                elif isinstance(s, str):
                    skills.append(s)

        # Extract benefits
        benefits: List[str] = []
        raw_benefits = raw_item.get("benefits") or []
        if isinstance(raw_benefits, list):
            for b in raw_benefits:
                if isinstance(b, dict):
                    b_name = b.get("benefitName") or b.get("name")
                    if b_name:
                        benefits.append(b_name)
                elif isinstance(b, str):
                    benefits.append(b)

        # Descriptions
        desc_html = raw_item.get("jobDescription") or ""
        desc_text = clean_html(desc_html)

        req_html = raw_item.get("jobRequirement") or ""
        req_text = clean_html(req_html) if req_html else None

        job_level = raw_item.get("jobLevelVI") or raw_item.get("jobLevel") or None

        years_exp = raw_item.get("yearsOfExperience")
        experience = f"{years_exp} năm" if years_exp and years_exp > 0 else None

        posted_date = (
            raw_item.get("approvedOn")
            or raw_item.get("publishedDate")
            or raw_item.get("prettyApprovedOn")
        )
        expired_date = raw_item.get("expiredOn") or raw_item.get("expiredDate")

        is_closed = bool(raw_item.get("isExpired") or raw_item.get("status") in ["expired", "closed"])

        role_category = self.role_classifier.classify(title, skills)

        return JobPosting(
            id=f"vietnamworks:{job_id}",
            source="vietnamworks",
            original_id=job_id,
            url=job_url,
            title=title.strip(),
            company_name=company.strip(),
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=job_level,
            employment_type=raw_item.get("typeWorkingName") or "Toàn thời gian",
            experience=experience,
            role_category=role_category,
            description_text=desc_text,
            description_html=desc_html,
            requirements_text=req_text,
            benefits=benefits,
            posted_date=str(posted_date) if posted_date else None,
            expired_date=str(expired_date) if expired_date else None,
            is_closed=is_closed,
        )
