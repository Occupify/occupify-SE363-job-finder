import json
import re
from typing import Optional, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class TopCVParser(BaseParser):
    def parse(self, raw_html: str, url: str = "") -> Optional[JobPosting]:
        if not raw_html or not raw_html.strip():
            return None

        soup = BeautifulSoup(raw_html, "html.parser")

        # Extract Job ID from URL: /viec-lam/<slug>/<id>.html
        id_match = re.search(r"/(\d+)\.html", url)
        job_id = id_match.group(1) if id_match else ""
        if not job_id:
            slug_match = re.search(r"/viec-lam/([^/]+)", url)
            job_id = slug_match.group(1) if slug_match else str(hash(url))

        # Check for JSON-LD schema
        ld_data = None
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "{}")
                if isinstance(data, dict) and data.get("@type") == "JobPosting":
                    ld_data = data
                    break
            except Exception:
                continue

        # Title
        title = ""
        if ld_data and ld_data.get("title"):
            title = ld_data["title"]
        else:
            h1 = soup.find("h1")
            title = h1.get_text(strip=True) if h1 else ""

        # Company
        company_name = ""
        company_logo = None
        if ld_data and isinstance(ld_data.get("hiringOrganization"), dict):
            org = ld_data["hiringOrganization"]
            company_name = org.get("name") or ""
            company_logo = org.get("logo") or None
        if not company_name:
            comp_elem = (
                soup.find("a", class_=re.compile(r"company-name|name"))
                or soup.find("div", class_=re.compile(r"company-name"))
            )
            if comp_elem:
                company_name = comp_elem.get_text(strip=True)

        # Experience, Salary, Locations, Deadline from header boxes
        experience = None
        salary_str = None
        locations: List[str] = []
        expired_date = None

        # 1. Salary Box
        salary_box = soup.find(class_=re.compile(r"box-header-job__salary|job-detail__info--salary"))
        if salary_box:
            raw_s = salary_box.get_text(" ", strip=True)
            raw_s = re.sub(r"Tra cứu lương.*$", "", raw_s, flags=re.I).strip()
            if raw_s:
                salary_str = raw_s

        # 2. List Info Items (Location, Exp, Salary, Deadline)
        info_items = soup.find_all(class_=re.compile(r"box-header-job-list-info__item$|job-detail__info--item$"))
        for item in info_items:
            text = item.get_text(" ", strip=True)
            lower = text.lower()
            if any(k in lower for k in ["mức lương", "thu nhập", "lương"]):
                if not salary_str:
                    salary_str = re.sub(r"^(?:mức lương|thu nhập|lương)[:\s]*", "", text, flags=re.I).strip()
            elif "địa điểm" in lower:
                loc_clean = re.sub(r"^địa điểm[:\s]*", "", text, flags=re.I).strip()
                for l_part in loc_clean.split(","):
                    p = l_part.strip()
                    if p and p not in locations:
                        locations.append(p)
            elif "kinh nghiệm" in lower:
                experience = re.sub(r"^kinh nghiệm[:\s]*", "", text, flags=re.I).strip()
            elif "hạn" in lower:
                expired_date = re.sub(r"^hạn (?:ứng tuyển|nộp hồ sơ)[:\s]*", "", text, flags=re.I).strip()

        # Fallback to JSON-LD location if empty
        if ld_data and not locations:
            raw_loc = ld_data.get("jobLocation")
            if isinstance(raw_loc, dict):
                addr = raw_loc.get("address", {})
                parts = [addr.get("streetAddress"), addr.get("addressLocality"), addr.get("addressRegion")]
                loc_text = ", ".join(p for p in parts if p)
                if loc_text:
                    locations.append(loc_text)
            elif isinstance(raw_loc, list):
                for r in raw_loc:
                    if isinstance(r, dict):
                        addr = r.get("address", {})
                        parts = [addr.get("streetAddress"), addr.get("addressLocality"), addr.get("addressRegion")]
                        loc_text = ", ".join(p for p in parts if p)
                        if loc_text and loc_text not in locations:
                            locations.append(loc_text)

        # Salary parsing
        if salary_str:
            salary = parse_salary_text(salary_str)
        elif ld_data and ld_data.get("baseSalary"):
            bs = ld_data["baseSalary"]
            val_obj = bs.get("value", {}) if isinstance(bs, dict) else {}
            curr = bs.get("currency") or "VND"
            if isinstance(val_obj, dict):
                salary = parse_salary_text(f"{val_obj.get('value')} {curr}")
            else:
                salary = parse_salary_text(str(val_obj))
        else:
            salary = SalaryInfo(raw="Thoả thuận", is_negotiable=True)

        # Descriptions & Requirements
        desc_html = ""
        desc_text = ""
        if ld_data and ld_data.get("description"):
            desc_html = ld_data["description"]
            desc_text = clean_html(desc_html)
        else:
            desc_box = soup.find("div", class_=re.compile(r"job-description|job-detail__box"))
            if desc_box:
                desc_html = str(desc_box)
                desc_text = clean_html(desc_html)

        # Skills (often in tags or keywords)
        skills: List[str] = []
        tags = soup.find_all("a", href=re.compile(r"/tim-viec-lam-.*cr\d+"))
        for t in tags[:6]:
            name = t.get_text(strip=True)
            if name and not name.lower().startswith("việc làm") and name not in skills:
                skills.append(name)

        posted_date = ld_data.get("datePosted") if ld_data else None
        if not expired_date and ld_data:
            expired_date = ld_data.get("validThrough")

        return JobPosting(
            id=f"topcv:{job_id}",
            source="topcv",
            original_id=job_id,
            url=url,
            title=title.strip(),
            company_name=company_name.strip(),
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=None,
            employment_type="Toàn thời gian",
            experience=experience,
            description_text=desc_text,
            description_html=desc_html,
            requirements_text=None,
            benefits=[],
            posted_date=str(posted_date) if posted_date else None,
            expired_date=str(expired_date) if expired_date else None,
        )
