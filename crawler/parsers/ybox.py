import json
import re
from typing import Optional, Union, Dict, Any
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text


class YboxParser(BaseParser):
    """Parses Ybox recruitment posts from JSON objects or HTML SinglePostPage."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
        post = None
        if isinstance(raw_data, dict):
            post = raw_data
        else:
            soup = BeautifulSoup(raw_data, "html.parser")
            for s in soup.find_all("script"):
                if s.string and "window.__INITIAL_STATE__" in s.string:
                    try:
                        code = s.string.strip()
                        prefix = "window.__INITIAL_STATE__ ="
                        start = code.find(prefix) + len(prefix)
                        raw_json = code[start:].strip().split("; window.")[0].strip()
                        data = json.loads(raw_json)
                        post = data.get("SinglePostPage", {}).get("post", {})
                        break
                    except Exception:
                        continue

        if not post:
            return None

        job_id = str(post.get("_id") or post.get("id", ""))
        if not job_id:
            m = re.search(r"([0-9a-f]{24})", url)
            job_id = m.group(1) if m else str(abs(hash(url)))[:10]

        title = str(post.get("title") or "")
        if not title:
            return None

        company_name = str(post.get("nameCompany") or "Ybox Employer")
        if company_name == "None" or not company_name:
            # Fallback: try parsing company name from [HN] Công ty ... or [HCM] Công ty ... in title
            m = re.search(r"\]\s*(.*?)\s+Tuyển Dụng", title, re.IGNORECASE)
            company_name = m.group(1).strip() if m else "Ybox Employer"

        content = clean_html(str(post.get("content") or post.get("summary") or ""))
        desc_text = content if content else f"{title} tại {company_name}"

        post_slug = post.get("slug")
        canonical_url = url or (f"https://ybox.vn/tuyen-dung/{post_slug}" if post_slug else f"https://ybox.vn/tuyen-dung/{job_id}")

        return JobPosting(
            id=f"ybox:{job_id}",
            source="ybox",
            original_id=job_id,
            url=canonical_url,
            title=title,
            company_name=company_name,
            salary=parse_salary_text("Thương lượng"),
            description_text=desc_text,
        )
