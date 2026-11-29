import json
import re
from datetime import datetime, timezone
from typing import Optional, Union, Dict, Any, List
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting
from crawler.parsers.base import BaseParser, clean_html, parse_salary_text

_LOCATION_ALIASES = {
    "hcm": "Hồ Chí Minh",
    "tp.hcm": "Hồ Chí Minh",
    "tp hcm": "Hồ Chí Minh",
    "tphcm": "Hồ Chí Minh",
    "hồ chí minh": "Hồ Chí Minh",
    "ho chi minh": "Hồ Chí Minh",
    "hn": "Hà Nội",
    "hà nội": "Hà Nội",
    "ha noi": "Hà Nội",
    "đà nẵng": "Đà Nẵng",
    "da nang": "Đà Nẵng",
    "remote": "Remote",
    "cần thơ": "Cần Thơ",
    "hải phòng": "Hải Phòng",
    "bình dương": "Bình Dương",
    "đồng nai": "Đồng Nai",
    "toàn quốc": "Toàn quốc",
    "online": "Online",
    "hybrid": "Hybrid",
}


def _normalize_location_token(raw: str) -> Optional[str]:
    cleaned = raw.strip()
    if not cleaned:
        return None
    return _LOCATION_ALIASES.get(cleaned.lower())


def _extract_ybox_locations(post: Dict[str, Any], title: str) -> List[str]:
    locations: List[str] = []

    def add_loc(val: Any) -> None:
        if isinstance(val, dict):
            add_loc(val.get("name") or val.get("title") or val.get("label") or "")
            return
        if isinstance(val, list):
            for item in val:
                add_loc(item)
            return
        if not val:
            return
        for part in re.split(r"[,/|;]+", str(val)):
            text = part.strip()
            if not text:
                continue
            normalized = _normalize_location_token(text) or text
            if normalized not in locations:
                locations.append(normalized)

    add_loc(post.get("city"))
    add_loc(post.get("location"))

    # Parse title bracket tags like [HCM], [HN], [Đà Nẵng], [Remote]
    for tag in re.findall(r"\[([^\]]+)\]", title):
        for part in re.split(r"[,/|&-]+", tag):
            mapped = _normalize_location_token(part)
            if mapped and mapped not in locations:
                locations.append(mapped)

    return locations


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

        locations = _extract_ybox_locations(post, title)

        raw_exp = post.get("timeEnd") or post.get("expiredAt")
        expired_date: Optional[str] = None
        if raw_exp:
            if isinstance(raw_exp, (int, float)):
                ts = raw_exp / 1000.0 if raw_exp > 1e12 else float(raw_exp)
                expired_date = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
            else:
                expired_date = str(raw_exp).strip() or None

        return JobPosting(
            id=f"ybox:{job_id}",
            source="ybox",
            original_id=job_id,
            url=canonical_url,
            title=title,
            company_name=company_name,
            locations=locations,
            salary=parse_salary_text("Thương lượng"),
            expired_date=expired_date,
            description_text=desc_text,
        )
