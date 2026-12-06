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
    "đn": "Đà Nẵng",
    "dn": "Đà Nẵng",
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


def extract_initial_state(html: str) -> Optional[Dict[str, Any]]:
    """Extract and parse window.__INITIAL_STATE__ JSON from a Ybox SSR HTML page."""
    if not html or "window.__INITIAL_STATE__" not in html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    for s in soup.find_all("script"):
        txt = s.string or s.get_text() or ""
        if "window.__INITIAL_STATE__" not in txt:
            continue
        idx = txt.find("window.__INITIAL_STATE__")
        eq = txt.find("=", idx)
        if eq == -1:
            continue
        raw_json = txt[eq + 1 :].strip()
        raw_json = raw_json.split("; window.")[0].strip().rstrip(";")
        try:
            data = json.loads(raw_json)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _normalize_ybox_date(raw_val: Any) -> Optional[str]:
    """Normalize Ybox date values (epoch ms/s, JS Date strings, or ISO strings) to ISO 8601."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        ts = raw_val / 1000.0 if raw_val > 1e12 else float(raw_val)
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    text = str(raw_val).strip()
    if not text:
        return None
    # Handle JS Date.toString(): "Thu Dec 03 2026 17:06:03 GMT+0700 (Indochina Time)"
    js_cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", text)
    if "GMT" in js_cleaned:
        try:
            dt = datetime.strptime(js_cleaned, "%a %b %d %Y %H:%M:%S GMT%z")
            return dt.isoformat()
        except ValueError:
            pass
    return text


def _normalize_location_token(raw: str) -> Optional[str]:
    cleaned = raw.strip()
    if not cleaned:
        return None
    return _LOCATION_ALIASES.get(cleaned.lower())


def _extract_ybox_locations(post: Dict[str, Any], title: str) -> List[str]:
    locations: List[str] = []

    def add_loc(val: Any) -> None:
        if isinstance(val, dict):
            add_loc(
                val.get("name")
                or val.get("title")
                or val.get("label")
                or val.get("addressRegion")
                or val.get("addressLocality")
                or val.get("address")
                or ""
            )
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
    add_loc(post.get("jobLocation"))

    # Parse title bracket tags like [HCM], [HN], [Đà Nẵng], [Remote]
    for tag in re.findall(r"\[([^\]]+)\]", title):
        for part in re.split(r"[,/|&-]+", tag):
            mapped = _normalize_location_token(part)
            if mapped and mapped not in locations:
                locations.append(mapped)

    return locations


def _extract_jsonld_job(soup: BeautifulSoup) -> Optional[Dict[str, Any]]:
    for sc in soup.find_all("script", type="application/ld+json"):
        raw = sc.string or sc.get_text() or ""
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                return item
    return None


class YboxParser(BaseParser):
    """Parses Ybox recruitment posts from JSON objects, SSR __INITIAL_STATE__, JSON-LD, or HTML DOM."""

    def parse(self, raw_data: Union[str, Dict[str, Any]], url: str = "") -> Optional[JobPosting]:
        post: Optional[Dict[str, Any]] = None
        if isinstance(raw_data, dict):
            post = raw_data
        elif isinstance(raw_data, str) and raw_data.strip():
            state = extract_initial_state(raw_data)
            if isinstance(state, dict):
                single_post_page = state.get("SinglePostPage")
                candidate = single_post_page.get("post") if isinstance(single_post_page, dict) else None
                if isinstance(candidate, dict) and (candidate.get("_id") or candidate.get("title")):
                    post = candidate

            if not post:
                soup = BeautifulSoup(raw_data, "html.parser")
                ld = _extract_jsonld_job(soup)
                if ld:
                    org = ld.get("hiringOrganization")
                    org_name = org.get("name") if isinstance(org, dict) else (str(org) if org else "")
                    post = {
                        "id": ld.get("identifier", {}).get("value") if isinstance(ld.get("identifier"), dict) else ld.get("identifier"),
                        "title": ld.get("title"),
                        "nameCompany": org_name,
                        "content": ld.get("description") or "",
                        "jobLocation": ld.get("jobLocation"),
                        "datePosted": ld.get("datePosted"),
                        "validThrough": ld.get("validThrough"),
                    }
                else:
                    h1 = soup.select_one("h1")
                    og_title = soup.find("meta", attrs={"property": "og:title"})
                    title_text = (
                        h1.get_text(strip=True)
                        if h1 and h1.get_text(strip=True)
                        else (og_title.get("content", "").strip() if og_title else "")
                    )
                    if title_text:
                        desc_el = soup.select_one("article, .post-content, .content-post, .detail-content")
                        meta_desc = soup.find("meta", attrs={"name": "description"})
                        content_raw = (
                            str(desc_el)
                            if desc_el
                            else (meta_desc.get("content", "") if meta_desc else "")
                        )
                        time_el = soup.select_one("time[datetime]")
                        pub_meta = soup.find("meta", attrs={"property": "article:published_time"})
                        posted_raw = (
                            time_el.get("datetime")
                            if time_el and time_el.get("datetime")
                            else (pub_meta.get("content") if pub_meta else None)
                        )
                        post = {
                            "title": title_text,
                            "content": content_raw,
                            "publishedAt": posted_raw,
                        }

        if not post:
            return None

        job_id = str(post.get("_id") or post.get("id") or "").strip()
        if not job_id:
            m = re.search(r"([0-9a-f]{24})", url)
            job_id = m.group(1) if m else str(abs(hash(url or str(post.get("title", "")))))[:10]

        title = str(post.get("title") or "").strip()
        if not title:
            return None

        raw_company = post.get("nameCompany")
        company_name = str(raw_company).strip() if raw_company else ""
        if not company_name or company_name == "None":
            # Fallback: try parsing company name from [HN] Công ty ... or [HCM] Công ty ... in title
            m = re.search(r"\]\s*(.*?)\s+Tuyển Dụng", title, re.IGNORECASE)
            company_name = m.group(1).strip() if m else "Ybox Employer"

        content = clean_html(str(post.get("content") or post.get("summary") or ""))
        desc_text = content if content else f"{title} tại {company_name}"

        post_slug = post.get("slug")
        canonical_url = url or (
            f"https://ybox.vn/tuyen-dung/{post_slug}"
            if post_slug
            else f"https://ybox.vn/tuyen-dung/{job_id}"
        )

        locations = _extract_ybox_locations(post, title)

        posted_date = _normalize_ybox_date(
            post.get("publishedAt")
            or post.get("acceptedAt")
            or post.get("createdAt")
            or post.get("datePosted")
            or post.get("updatedAt")
        )

        expired_date = _normalize_ybox_date(
            post.get("deadline")
            or post.get("deadlineNumber")
            or post.get("timeEnd")
            or post.get("expiredAt")
            or post.get("validThrough")
        )

        return JobPosting(
            id=f"ybox:{job_id}",
            source="ybox",
            original_id=job_id,
            url=canonical_url,
            title=title,
            company_name=company_name,
            locations=locations,
            salary=parse_salary_text("Thương lượng"),
            posted_date=posted_date,
            expired_date=expired_date,
            description_text=desc_text,
        )
