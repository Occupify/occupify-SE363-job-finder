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
DEFAULT_DELAY_MIN = 1.0
DEFAULT_DELAY_MAX = 2.2
DEFAULT_MAX_RETRIES = 3
DEFAULT_HITS_PER_PAGE = 50

# Default headers
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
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
PG_PASSWORD = os.getenv("PG_PASSWORD", "crawljd_secret")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
