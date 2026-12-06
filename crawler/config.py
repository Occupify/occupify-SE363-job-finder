import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = DATA_DIR / "jobs.db"
DEFAULT_JSONL_PATH = DATA_DIR / "all_jobs.jsonl"
DEFAULT_ROLES_PATH = BASE_DIR / "data" / "mappings" / "roles.json"
if not DEFAULT_ROLES_PATH.exists():
    DEFAULT_ROLES_PATH = Path(__file__).resolve().parent / "roles.json"

# Crawling settings
REQUEST_TIMEOUT = 25
DEFAULT_DELAY_MIN = 1.5
DEFAULT_DELAY_MAX = 3.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_HITS_PER_PAGE = 50
DEFAULT_MAX_SAFETY_PAGES = int(os.getenv("CRAWLER_MAX_SAFETY_PAGES", "500"))
_raw_max_pages = os.getenv("CRAWLER_MAX_PAGES_PER_PLATFORM", "25").strip()
CRAWLER_MAX_PAGES_PER_PLATFORM = int(_raw_max_pages) if (_raw_max_pages.isdigit() and int(_raw_max_pages) > 0) else None
EXPIRED_RETENTION_DAYS = int(os.getenv("EXPIRED_RETENTION_DAYS", "30"))
CRAWLER_SCHEDULE_TIME = os.getenv("CRAWLER_SCHEDULE_TIME", "01:00")
CRAWLER_DISABLED_PLATFORMS = {
    p.strip().lower()
    for p in os.getenv("CRAWLER_DISABLED_PLATFORMS", "").split(",")
    if p.strip()
}

# Modern desktop User-Agents pool for rotation
USER_AGENTS_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36 Edg/123.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]

# TLS impersonation profiles supported by curl_cffi
IMPERSONATE_PROFILES = ["chrome124", "chrome120", "safari17_0", "edge101"]

# Per-platform pacing & anti-bot policies (10 active Vietnam platforms)
DOMAIN_CRAWL_POLICIES = {
    "vietnamworks": {
        "delay_min": 1.0,
        "delay_max": 2.0,
        "cooldown_on_block": 25.0,
    },
    "topdev": {
        "delay_min": 1.0,
        "delay_max": 2.0,
        "cooldown_on_block": 25.0,
    },
    "careerviet": {
        "delay_min": 2.0,
        "delay_max": 3.5,
        "cooldown_on_block": 30.0,
    },
    "glints": {
        "delay_min": 1.5,
        "delay_max": 2.5,
        "cooldown_on_block": 25.0,
    },
    "careerlink": {
        "delay_min": 2.0,
        "delay_max": 4.0,
        "cooldown_on_block": 30.0,
    },
    "ybox": {
        "delay_min": 1.5,
        "delay_max": 2.5,
        "cooldown_on_block": 25.0,
    },
    "job3s": {
        "delay_min": 1.5,
        "delay_max": 3.0,
        "cooldown_on_block": 30.0,
    },
    "joboko": {
        "delay_min": 1.5,
        "delay_max": 3.0,
        "cooldown_on_block": 30.0,
    },
    "devwork": {
        "delay_min": 1.5,
        "delay_max": 3.0,
        "cooldown_on_block": 30.0,
    },
    "aniday": {
        "delay_min": 1.5,
        "delay_max": 3.0,
        "cooldown_on_block": 30.0,
    },
}

# Default headers
DEFAULT_HEADERS = {
    "User-Agent": USER_AGENTS_POOL[0],
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
}

# Redis settings
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# PostgreSQL & pgvector settings
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_DB = os.getenv("PG_DB", "crawljd")
PG_USER = os.getenv("PG_USER", "crawljd")
PG_PASSWORD = os.getenv("PG_PASSWORD", "")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
