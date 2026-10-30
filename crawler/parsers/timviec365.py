import re
import logging
from typing import Optional, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo
from crawler.models.role_matcher import RoleClassifier
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text

logger = logging.getLogger(__name__)


class TimViec365Parser(BaseParser):
    def __init__(self):
        self.role_classifier = RoleClassifier()

    def parse(self, raw_html: str, url: str = "") -> Optional[JobPosting]:
        if not raw_html or not raw_html.strip():
            return None

        soup = BeautifulSoup(raw_html, "html.parser")

        # 1. Extract job ID from URL (e.g. /...-p2070690.html)
        job_id = ""
        m = re.search(r"-p(\d+)\.html", url)
        if m:
            job_id = m.group(1)
        else:
            m_slug = re.search(r"/([^/]+)\.html", url)
            job_id = m_slug.group(1) if m_slug else str(hash(url))

        # 2. Extract Title
        title = ""
        h1 = soup.select_one("h1.titleNew, h1")
        if h1:
            title = h1.get_text(strip=True)
        if not title:
            title = soup.title.string.strip() if soup.title else "IT Position"

        # 3. Extract Company
        company_name = ""
        company_logo: Optional[str] = None

        # Look for company link (usually formatted with -co[id])
        for a in soup.find_all("a", href=True):
            if "-co" in a["href"] or "nha-tuyen-dung" in a["href"]:
                txt = a.get_text(strip=True)
                if len(txt) > 3 and txt.lower() not in ["xem trang", "công ty", "xem trang công ty", "2 ngày", "1 ngày"]:
                    company_name = txt
                    break

        if not company_name:
            comp_box = soup.select_one(".name_com, .com_name, .box_com_name")
            if comp_box:
                company_name = comp_box.get_text(strip=True)

        logo_img = soup.select_one(".boxAvtNtd img, .avt_com img")
        if logo_img and logo_img.get("src"):
            company_logo = logo_img["src"]

        # 4. Extract Salary
        salary = SalaryInfo()
        header_box = soup.select_one(".boxTitleNameNtd, .box_salary")
        if header_box:
            header_txt = header_box.get_text(strip=True)
            sal_m = re.search(r"(\d+[\.\d\s]*\s*(?:triệu|vnđ|vnd|usd|\$)|thỏa thuận|thoả thuận)", header_txt, re.I)
            if sal_m:
                salary = parse_salary_text(sal_m.group(1))

        if not salary.raw:
            for item in soup.select(".item_info"):
                txt = item.get_text(strip=True)
                if any(k in txt.lower() for k in ["vnđ", "triệu", "usd", "thỏa thuận"]):
                    salary = parse_salary_text(txt)
                    break

        # 5. Extract Sections via h2.titleInfoSpecific
        desc_text = ""
        req_text = ""
        benefits: List[str] = []
        locations: List[str] = []
        employment_type = "FULL_TIME"

        for h2 in soup.find_all(["h2", "h3"], class_=re.compile(r"titleInfoSpecific|title_detail")):
            header_title = h2.get_text(strip=True).lower()
            content_elem = h2.find_next_sibling()
            content_text = clean_html(str(content_elem)) if content_elem else ""

            if "mô tả" in header_title:
                desc_text = content_text
            elif "yêu cầu" in header_title:
                req_text = content_text
            elif "quyền lợi" in header_title:
                benefits = [b.strip() for b in content_text.splitlines() if b.strip()]
            elif "địa điểm" in header_title:
                locations = [content_text] if content_text else []
            elif "thời gian" in header_title:
                employment_type = content_text

        # Fallback locations from .item_info
        if not locations:
            for item in soup.select(".item_info"):
                txt = item.get_text(strip=True)
                if any(c in txt for c in ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Toàn quốc"]):
                    locations.append(txt)
                    break

        # 6. Deadlines and Expired Status
        expired_date: Optional[str] = None
        posted_date: Optional[str] = None
        is_closed = False

        # Look for p.txtHanNop (Hạn nộp hồ sơ: 07/11/2026)
        han_nop = soup.select_one("p.txtHanNop, .txt_han_nop")
        if han_nop:
            txt_han = han_nop.get_text(strip=True)
            d_m = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", txt_han)
            if d_m:
                expired_date = d_m.group(1)

        # Check popup / banner for expired status
        expired_banner = soup.select_one("p.title_ct_pp, .box_expired")
        if expired_banner:
            banner_class = expired_banner.get("class", [])
            banner_txt = expired_banner.get_text(strip=True).lower()
            if "hidden" not in banner_class and "hết hạn" in banner_txt:
                is_closed = True

        # Skills & Role category
        skills: List[str] = []
        for tag in soup.select(".item_tag, .tag_item, .box_key a"):
            s_txt = tag.get_text(strip=True)
            if s_txt and s_txt not in skills:
                skills.append(s_txt)

        role_category = self.role_classifier.classify(title, skills)

        return JobPosting(
            id=f"timviec365:{job_id}",
            source="timviec365",
            original_id=str(job_id),
            url=url,
            title=title.strip(),
            company_name=company_name.strip() or "Nhà Tuyển Dụng TimViec365",
            company_logo=company_logo,
            locations=locations,
            salary=salary,
            skills=skills,
            job_level=None,
            employment_type=employment_type,
            experience=None,
            role_category=role_category,
            description_text=desc_text,
            description_html=None,
            requirements_text=req_text if req_text else None,
            benefits=benefits,
            posted_date=posted_date,
            expired_date=expired_date,
            is_closed=is_closed,
        )
