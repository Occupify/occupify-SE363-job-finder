import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Union, Tuple, Set, Optional, Sequence
import psycopg
from psycopg.conninfo import make_conninfo
from pgvector import Vector
from pgvector.psycopg import register_vector

from crawler.models.freshness import parse_date_string

logger = logging.getLogger(__name__)

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_DB = os.getenv("PG_DB", "crawljd")
PG_USER = os.getenv("PG_USER", "crawljd")
PG_PASSWORD = os.getenv("PG_PASSWORD", "")

VALID_JOB_STATUSES = {"RECRUITING", "EXPIRED", "ALL"}

CONFIGURED_PLATFORMS: Tuple[str, ...] = (
    "vietnamworks",
    "itviec",
    "topcv",
    "topdev",
    "careerlink",
    "timviec365",
    "indeed",
    "glints",
    "careerviet",
    "jobsgo",
    "vieclam24h",
    "123job",
    "ybox",
)

CANONICAL_LOCATIONS: Tuple[str, ...] = (
    "Hồ Chí Minh",
    "Hà Nội",
    "Đà Nẵng",
    "Remote",
    "Cần Thơ",
    "Hải Phòng",
    "Bình Dương",
    "Bắc Ninh",
    "Đồng Nai",
)

_LOCATION_ASCII_MAP: Tuple[Tuple[str, str], ...] = (
    ("Ho Chi Minh", "Hồ Chí Minh"),
    ("Ha Noi", "Hà Nội"),
    ("Hanoi", "Hà Nội"),
    ("Da Nang", "Đà Nẵng"),
    ("Danang", "Đà Nẵng"),
    ("Can Tho", "Cần Thơ"),
    ("Hai Phong", "Hải Phòng"),
    ("Binh Duong", "Bình Dương"),
    ("Bac Ninh", "Bắc Ninh"),
    ("Dong Nai", "Đồng Nai"),
)

_LOCATION_ASCII_LOOKUP: Dict[str, str] = {src.lower(): dst for src, dst in _LOCATION_ASCII_MAP}
_LOCATION_ASCII_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(src) for src, _ in _LOCATION_ASCII_MAP) + r")\b",
    re.IGNORECASE,
)


def normalize_location_text(raw: Optional[str]) -> str:
    """Normalize ASCII Vietnamese province names to canonical accented forms (idempotent, ReDoS-safe)."""
    if raw is None:
        return ""
    text = str(raw)
    if not text:
        return ""
    return _LOCATION_ASCII_RE.sub(lambda m: _LOCATION_ASCII_LOOKUP[m.group(0).lower()], text)


def _build_location_backfill_sql() -> str:
    """Build idempotent PostgreSQL UPDATE SQL to normalize ASCII province names in jobs.locations."""
    expr = "locations"
    for src, dst in _LOCATION_ASCII_MAP:
        expr = f"regexp_replace({expr}, '\\m{src}\\M', '{dst}', 'gi')"
    pattern = "|".join(src for src, _ in _LOCATION_ASCII_MAP)
    return (
        f"UPDATE jobs SET locations = {expr} "
        f"WHERE locations IS NOT NULL AND locations ~* '\\m({pattern})\\M';"
    )


def normalize_job_status(status: Optional[str]) -> str:
    """Normalize and validate job status filter ('RECRUITING', 'EXPIRED', 'ALL')."""
    if status is None:
        return "RECRUITING"
    if not isinstance(status, str):
        raise ValueError(f"Invalid job status type: {type(status).__name__}")
    cleaned = status.strip().upper()
    if not cleaned:
        return "RECRUITING"
    if cleaned not in VALID_JOB_STATUSES:
        raise ValueError(
            f"Invalid job status '{status}'. Must be one of: {', '.join(sorted(VALID_JOB_STATUSES))}"
        )
    return cleaned


def _sanitize_text(value: Optional[str], max_len: int, lower: bool = False) -> str:
    if value is None:
        return ""
    cleaned = str(value).replace("\x00", "").strip()
    if lower:
        cleaned = cleaned.lower()
    return cleaned[:max_len]


def _normalize_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        return _normalize_utc(dt).isoformat().replace("+00:00", "Z")
    return str(dt)


def _coerce_vector(val: Any) -> Optional[List[float]]:
    """Safely coerce None, list/tuple, pgvector.Vector, numpy.ndarray, or pgvector text into List[float]."""
    if val is None or isinstance(val, bool):
        return None

    items: Any = None
    if isinstance(val, Vector) or (hasattr(val, "to_list") and callable(val.to_list)):
        try:
            items = val.to_list()
        except Exception:
            return None
    elif hasattr(val, "tolist") and callable(val.tolist):
        try:
            items = val.tolist()
        except Exception:
            return None
    elif isinstance(val, (list, tuple)):
        items = val
    elif isinstance(val, str):
        s = val.strip()
        if not (s.startswith("[") and s.endswith("]")):
            return None
        inner = s[1:-1].strip()
        if not inner:
            return None
        items = [part.strip() for part in inner.split(",")]
    else:
        return None

    if not isinstance(items, (list, tuple)) or len(items) == 0:
        return None

    out: List[float] = []
    for elem in items:
        if isinstance(elem, bool):
            return None
        try:
            f = float(elem)
        except (ValueError, TypeError):
            return None
        if not math.isfinite(f):
            return None
        out.append(f)
    return out


def _normalize_locations_list(val: Any) -> List[str]:
    """Normalize CV locations input (None, CSV string, or iterable) into a clean List[str]."""
    if val is None:
        return []
    if isinstance(val, str):
        raw_items = val.split(",")
    elif isinstance(val, (list, tuple)):
        raw_items = list(val)
    else:
        return []
    cleaned: List[str] = []
    for item in raw_items:
        text = _sanitize_text(str(item) if item is not None else "", 128)
        if text:
            cleaned.append(text)
    return cleaned


def _normalize_experience_years(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        f = float(val)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _normalize_skills_text(val: Any) -> str:
    if isinstance(val, (list, tuple)):
        return ", ".join(
            str(s).replace("\x00", "").strip()
            for s in val
            if str(s).replace("\x00", "").strip()
        )
    return str(val or "").replace("\x00", "")


def _normalize_cv_row(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    if "embedding" in row_dict:
        row_dict["embedding"] = _coerce_vector(row_dict["embedding"])
    if "locations" in row_dict:
        row_dict["locations"] = _normalize_locations_list(row_dict["locations"])
    if "experience_years" in row_dict:
        row_dict["experience_years"] = _normalize_experience_years(row_dict["experience_years"])
    if "summary_text" in row_dict:
        row_dict["summary_text"] = str(row_dict["summary_text"] or "")
    if "raw_text_length" in row_dict:
        row_dict["raw_text_length"] = int(row_dict["raw_text_length"] or 0)
    if "has_embedding" in row_dict:
        row_dict["has_embedding"] = bool(row_dict["has_embedding"])
    return row_dict


_SAFE_CRAWLED_TS_SQL = (
    "CASE WHEN TRIM(COALESCE(crawled_at, '')) ~ "
    "'^(000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})-"
    "((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])"
    "|(0[469]|11)-(0[1-9]|[12][0-9]|30)"
    "|02-(0[1-9]|1[0-9]|2[0-9]))"
    "([T ]([01][0-9]|2[0-3]):[0-5][0-9](:[0-5][0-9](\\.[0-9]+)?)?"
    "(Z|[+-](0[0-9]|1[0-4]):?[0-5][0-9])?)?$' "
    "THEN CASE WHEN SUBSTRING(TRIM(crawled_at), 6, 5) <> '02-29' "
    "THEN TRIM(crawled_at)::timestamptz "
    "WHEN MOD(CAST(SUBSTRING(TRIM(crawled_at), 1, 4) AS INTEGER), 4) = 0 "
    "AND (MOD(CAST(SUBSTRING(TRIM(crawled_at), 1, 4) AS INTEGER), 100) <> 0 "
    "OR MOD(CAST(SUBSTRING(TRIM(crawled_at), 1, 4) AS INTEGER), 400) = 0) "
    "THEN TRIM(crawled_at)::timestamptz ELSE NULL END "
    "ELSE NULL END"
)


class PgVectorStorage:
    """PostgreSQL storage with pgvector for job postings and embeddings."""

    def __init__(
        self,
        host: str = PG_HOST,
        port: int = PG_PORT,
        dbname: str = PG_DB,
        user: str = PG_USER,
        password: str = PG_PASSWORD,
        dim: int = 1024,
    ):
        effective_pw = password
        if not effective_pw:
            if os.getenv("APP_ENV", "development").lower() == "production":
                raise RuntimeError("PG_PASSWORD environment variable must be set in production.")
            logger.warning("PG_PASSWORD unset; using local development default.")
            effective_pw = "crawljd_secret"
        self.conn_info = make_conninfo(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=effective_pw,
        )
        self.dim = int(dim)
        self._init_db()

    def _get_connection(
        self,
        statement_timeout_ms: Optional[int] = None,
        register_vec: bool = True,
        autocommit: bool = True,
    ) -> psycopg.Connection:
        conn = psycopg.connect(self.conn_info, autocommit=autocommit, connect_timeout=5)
        if register_vec:
            register_vector(conn)
        if statement_timeout_ms is not None and statement_timeout_ms > 0:
            with conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(statement_timeout_ms)};")
        return conn

    def _init_db(self) -> None:
        """Initialize pgvector extension and jobs table."""
        with self._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id VARCHAR(128) PRIMARY KEY,
                        source VARCHAR(32) NOT NULL,
                        original_id VARCHAR(64) NOT NULL,
                        url TEXT NOT NULL,
                        title TEXT NOT NULL,
                        company_name TEXT NOT NULL,
                        company_logo TEXT,
                        locations TEXT,
                        salary_raw TEXT,
                        salary_currency TEXT,
                        salary_min REAL,
                        salary_max REAL,
                        salary_is_negotiable INTEGER DEFAULT 0,
                        skills TEXT,
                        job_level TEXT,
                        employment_type TEXT,
                        experience TEXT,
                        role_category TEXT,
                        is_closed INTEGER DEFAULT 0,
                        description_text TEXT,
                        description_html TEXT,
                        requirements_text TEXT,
                        benefits TEXT,
                        posted_date TEXT,
                        expired_date TEXT,
                        crawled_at TEXT NOT NULL,
                        embedding_text TEXT,
                        embedding vector({self.dim}),
                        embedded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                # Fail fast on dimension mismatch instead of silently wiping stored embeddings
                cur.execute("""
                    SELECT atttypmod FROM pg_attribute 
                    WHERE attrelid = 'jobs'::regclass AND attname = 'embedding';
                """)
                row = cur.fetchone()
                if row and row[0] != self.dim and row[0] != -1:
                    raise ValueError(f"Vector dimension mismatch on jobs.embedding: found {row[0]}, expected {self.dim}")

                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_source ON jobs (source);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_role ON jobs (role_category);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_level ON jobs (job_level);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_closed ON jobs (is_closed);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);")

                # Additive expand-only migration for expired job retention pruning
                cur.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS expired_at TIMESTAMPTZ;")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_expired_at ON jobs (expired_at) WHERE is_closed = 1;")

                # Idempotent backfill normalizing ASCII Vietnamese province names in pre-existing rows
                cur.execute(_build_location_backfill_sql())

                # Gateway user tracking table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        user_id VARCHAR(128) PRIMARY KEY,
                        email VARCHAR(320) NOT NULL DEFAULT '',
                        role VARCHAR(64) NOT NULL DEFAULT '',
                        first_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        request_count INTEGER NOT NULL DEFAULT 1
                    );
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);")

                # Persisted user CV metadata table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS user_cvs (
                        cv_id VARCHAR(64) PRIMARY KEY,
                        user_id VARCHAR(128) NOT NULL,
                        original_filename VARCHAR(255) NOT NULL,
                        stored_path TEXT NOT NULL,
                        content_type VARCHAR(128) NOT NULL DEFAULT '',
                        file_size INTEGER NOT NULL,
                        sha256 VARCHAR(64) NOT NULL,
                        inferred_role TEXT DEFAULT '',
                        inferred_level TEXT DEFAULT '',
                        skills TEXT DEFAULT '',
                        uploaded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_user_cvs_user_id ON user_cvs (user_id, uploaded_at DESC);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_user_cvs_user_sha ON user_cvs (user_id, sha256);")

                # Zero-downtime additive expand-only migrations for CV profiles & embeddings
                cur.execute(f"ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS embedding vector({self.dim});")
                cur.execute("ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS locations TEXT[] DEFAULT '{}';")
                cur.execute("ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS experience_years DOUBLE PRECISION;")
                cur.execute("ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS summary_text TEXT DEFAULT '';")
                cur.execute("ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS raw_text_length INTEGER DEFAULT 0;")

    def save_batch(
        self,
        records: List[Tuple[Union[Dict[str, Any], Any], Optional[List[float]], str]],
    ) -> int:
        """Upsert a batch of jobs with optional embeddings and embedding_text."""
        if not records:
            return 0

        insert_sql = """
            INSERT INTO jobs (
                id, source, original_id, url, title, company_name, company_logo,
                locations, salary_raw, salary_currency, salary_min, salary_max,
                salary_is_negotiable, skills, job_level, employment_type,
                experience, role_category, is_closed, description_text,
                description_html, requirements_text, benefits, posted_date,
                expired_date, crawled_at, embedding_text, embedding, embedded_at
            ) VALUES (
                %(id)s, %(source)s, %(original_id)s, %(url)s, %(title)s, %(company_name)s, %(company_logo)s,
                %(locations)s, %(salary_raw)s, %(salary_currency)s, %(salary_min)s, %(salary_max)s,
                %(salary_is_negotiable)s, %(skills)s, %(job_level)s, %(employment_type)s,
                %(experience)s, %(role_category)s, %(is_closed)s, %(description_text)s,
                %(description_html)s, %(requirements_text)s, %(benefits)s, %(posted_date)s,
                %(expired_date)s, %(crawled_at)s, %(embedding_text)s, %(embedding)s, CURRENT_TIMESTAMP
            )
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                company_name = EXCLUDED.company_name,
                locations = EXCLUDED.locations,
                salary_raw = EXCLUDED.salary_raw,
                salary_currency = EXCLUDED.salary_currency,
                salary_min = EXCLUDED.salary_min,
                salary_max = EXCLUDED.salary_max,
                skills = EXCLUDED.skills,
                job_level = EXCLUDED.job_level,
                experience = EXCLUDED.experience,
                role_category = EXCLUDED.role_category,
                is_closed = EXCLUDED.is_closed,
                description_text = EXCLUDED.description_text,
                requirements_text = EXCLUDED.requirements_text,
                posted_date = COALESCE(NULLIF(EXCLUDED.posted_date, ''), jobs.posted_date),
                expired_date = COALESCE(NULLIF(EXCLUDED.expired_date, ''), jobs.expired_date),
                crawled_at = EXCLUDED.crawled_at,
                expired_at = CASE
                    WHEN EXCLUDED.is_closed = 0 THEN NULL
                    ELSE COALESCE(jobs.expired_at, CURRENT_TIMESTAMP)
                END,
                embedding_text = COALESCE(NULLIF(EXCLUDED.embedding_text, ''), jobs.embedding_text),
                embedding = COALESCE(EXCLUDED.embedding, jobs.embedding),
                embedded_at = CASE WHEN EXCLUDED.embedding IS NOT NULL THEN CURRENT_TIMESTAMP ELSE jobs.embedded_at END;
        """

        rows = []
        for job, vector, emb_text in records:
            if hasattr(job, "to_flat_dict"):
                d = job.to_flat_dict()
            elif hasattr(job, "model_dump"):
                d = job.model_dump()
            elif hasattr(job, "dict"):
                d = job.dict()
            else:
                d = dict(job)

            skills_val = d.get("skills", "")
            if isinstance(skills_val, list):
                skills_val = ", ".join(skills_val)

            loc_val = d.get("locations", "")
            if isinstance(loc_val, list):
                loc_val = ", ".join(loc_val)
            loc_val = normalize_location_text(loc_val)

            raw_id = d.get("id")
            if raw_id is None or not str(raw_id).strip():
                raise ValueError("Job record missing required non-empty 'id'")
            vec_param = Vector([float(x) for x in vector]) if vector is not None else None

            row = {
                "id": str(raw_id).strip()[:128],
                "source": str(d.get("source") or "unknown")[:32],
                "original_id": str(d.get("original_id") or "")[:64],
                "url": str(d.get("url") or ""),
                "title": str(d.get("title") or ""),
                "company_name": str(d.get("company_name") or ""),
                "company_logo": d.get("company_logo") or "",
                "locations": loc_val or "",
                "salary_raw": d.get("salary_raw") or "",
                "salary_currency": d.get("salary_currency") or "VND",
                "salary_min": d.get("salary_min"),
                "salary_max": d.get("salary_max"),
                "salary_is_negotiable": int(d.get("salary_is_negotiable") or 0),
                "skills": skills_val or "",
                "job_level": d.get("job_level") or "",
                "employment_type": d.get("employment_type") or "",
                "experience": d.get("experience") or "",
                "role_category": d.get("role_category") or "",
                "is_closed": int(d.get("is_closed") or 0),
                "description_text": d.get("description_text") or "",
                "description_html": d.get("description_html") or "",
                "requirements_text": d.get("requirements_text") or "",
                "benefits": str(d.get("benefits") or ""),
                "posted_date": d.get("posted_date") or "",
                "expired_date": d.get("expired_date") or "",
                "crawled_at": str(d.get("crawled_at") or ""),
                "embedding_text": emb_text or "",
                "embedding": vec_param,
            }
            rows.append(row)

        with self._get_connection(autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(insert_sql, rows)

        return len(rows)

    def save_job(
        self,
        job: Union[Dict[str, Any], Any],
        embed: bool = False,
        embedder: Optional[Any] = None,
    ) -> bool:
        """Saves or updates a single job posting directly into PostgreSQL."""
        return self.save_jobs([job], embed=embed, embedder=embedder) == 1

    def save_jobs(
        self,
        jobs: List[Union[Dict[str, Any], Any]],
        embed: bool = False,
        embedder: Optional[Any] = None,
    ) -> int:
        """Batch upsert job postings into PostgreSQL, optionally computing embeddings on the fly."""
        if not jobs:
            return 0

        if embed:
            if embedder is None:
                from services.embedder import JobEmbedder
                embedder = JobEmbedder()
            records = embedder.embed_jobs(jobs)
        else:
            records = [(j, None, "") for j in jobs]

        return self.save_batch(records)

    def count(self) -> int:
        """Returns total row count."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM jobs;")
                return cur.fetchone()[0]

    def count_embedded(self) -> int:
        """Returns count of rows with non-null embeddings."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM jobs WHERE embedding IS NOT NULL;")
                return cur.fetchone()[0]

    def count_by_source(self) -> Dict[str, int]:
        """Returns job count grouped by source."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT source, COUNT(*) FROM jobs GROUP BY source;")
                return {row[0]: row[1] for row in cur.fetchall()}

    def count_by_role(self) -> Dict[str, int]:
        """Returns job count grouped by role category."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COALESCE(NULLIF(role_category, ''), 'unclassified'), COUNT(*) FROM jobs GROUP BY 1;"
                )
                return {row[0]: row[1] for row in cur.fetchall()}

    def count_by_level(self) -> Dict[str, int]:
        """Returns job count grouped by canonical job level."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COALESCE(NULLIF(job_level, ''), 'Unspecified'), COUNT(*) FROM jobs GROUP BY 1 ORDER BY 2 DESC;"
                )
                return {row[0]: row[1] for row in cur.fetchall()}

    def get_existing_ids(self, source: Optional[str] = None) -> Set[str]:
        """Fetch all stored job IDs in Postgres (optionally filtered by source)."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                if source:
                    cur.execute("SELECT id FROM jobs WHERE source = %s;", (source,))
                else:
                    cur.execute("SELECT id FROM jobs;")
                return {row[0] for row in cur.fetchall()}

    def get_all_jobs(self, limit: Optional[int] = None, offset: int = 0) -> List[Dict[str, Any]]:
        """Fetch stored job records as flat dicts."""
        sql = "SELECT * FROM jobs ORDER BY crawled_at DESC"
        params: List[Any] = []
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params.extend([limit, offset])
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description]
                return [dict(zip(columns, row)) for row in cur.fetchall()]

    def mark_expired_jobs(self, now: Optional[datetime] = None) -> int:
        """Mark active jobs whose expired_date is in the past as closed and backfill expired_at."""
        current_time = _normalize_utc(now)
        with self._get_connection(statement_timeout_ms=30000, register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, expired_date FROM jobs "
                        "WHERE is_closed = 0 AND expired_date IS NOT NULL AND expired_date != '';"
                    )
                    candidates = cur.fetchall()

                to_expire: List[Tuple[datetime, str]] = []
                for job_id, raw_expired_date in candidates:
                    try:
                        parsed_dt = parse_date_string(raw_expired_date, now=current_time)
                    except Exception as exc:
                        logger.debug("Skipping unparseable expired_date for job %s: %s", job_id, exc)
                        continue
                    if parsed_dt is not None and parsed_dt < current_time:
                        to_expire.append((parsed_dt, job_id))

                with conn.cursor() as cur:
                    if to_expire:
                        cur.executemany(
                            "UPDATE jobs "
                            "SET is_closed = 1, expired_at = COALESCE(expired_at, %s) "
                            "WHERE id = %s AND is_closed = 0;",
                            to_expire,
                        )
                    cur.execute(
                        "UPDATE jobs SET expired_at = CURRENT_TIMESTAMP "
                        "WHERE is_closed = 1 AND expired_at IS NULL;"
                    )

        return len(to_expire)

    def prune_expired_jobs(self, older_than_days: int = 30, now: Optional[datetime] = None) -> int:
        """Delete closed jobs whose expired_at is older than older_than_days."""
        if isinstance(older_than_days, bool) or int(older_than_days) < 0:
            raise ValueError("older_than_days must be a non-negative integer")
        current_time = _normalize_utc(now)
        cutoff = current_time - timedelta(days=int(older_than_days))

        with self._get_connection(statement_timeout_ms=30000, register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM jobs "
                        "WHERE is_closed = 1 AND expired_at IS NOT NULL AND expired_at < %s;",
                        (cutoff,),
                    )
                    return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

    def upsert_user(
        self,
        user_id: str,
        email: Optional[str] = None,
        role: Optional[str] = None,
    ) -> bool:
        """Atomically insert or update a gateway-authenticated user record."""
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a non-empty string")
        clean_user_id = _sanitize_text(user_id, 128)
        if not clean_user_id:
            raise ValueError("user_id must be a non-empty string")

        clean_email = _sanitize_text(email, 320, lower=True)
        clean_role = _sanitize_text(role, 64)

        sql = """
            INSERT INTO users (user_id, email, role, first_seen_at, last_seen_at, request_count)
            VALUES (%(user_id)s, %(email)s, %(role)s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 1)
            ON CONFLICT (user_id) DO UPDATE SET
                email = COALESCE(NULLIF(EXCLUDED.email, ''), users.email),
                role = COALESCE(NULLIF(EXCLUDED.role, ''), users.role),
                last_seen_at = CURRENT_TIMESTAMP,
                request_count = users.request_count + 1;
        """
        with self._get_connection(statement_timeout_ms=5000, register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    {
                        "user_id": clean_user_id,
                        "email": clean_email,
                        "role": clean_role,
                    },
                )
        return True

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single tracked user record by user_id, or None."""
        if not isinstance(user_id, str):
            return None
        clean_user_id = _sanitize_text(user_id, 128)
        if not clean_user_id:
            return None

        with self._get_connection(statement_timeout_ms=5000, register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id, email, role, first_seen_at, last_seen_at, request_count "
                    "FROM users WHERE user_id = %s;",
                    (clean_user_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                columns = [desc[0] for desc in cur.description]
                return dict(zip(columns, row))

    def save_user_cv(self, cv_record: Dict[str, Any]) -> str:
        """Insert or update persisted CV metadata, profile, and optional embedding in user_cvs and return cv_id."""
        if not isinstance(cv_record, dict):
            raise ValueError("cv_record must be a dict")
        clean_cv_id = _sanitize_text(cv_record.get("cv_id"), 64)
        clean_user_id = _sanitize_text(cv_record.get("user_id"), 128)
        clean_filename = _sanitize_text(cv_record.get("original_filename"), 255)
        clean_stored_path = _sanitize_text(cv_record.get("stored_path"), 2048)

        if not clean_cv_id:
            raise ValueError("cv_record missing required non-empty 'cv_id'")
        if not clean_user_id:
            raise ValueError("cv_record missing required non-empty 'user_id'")
        if not clean_filename:
            raise ValueError("cv_record missing required non-empty 'original_filename'")
        if not clean_stored_path:
            raise ValueError("cv_record missing required non-empty 'stored_path'")

        skills_text = _normalize_skills_text(cv_record.get("skills", ""))
        coerced_embedding = _coerce_vector(cv_record.get("embedding"))
        embedding_param = Vector(coerced_embedding) if coerced_embedding is not None else None
        locations_list = _normalize_locations_list(cv_record.get("locations"))
        experience_years = _normalize_experience_years(cv_record.get("experience_years"))
        summary_text = _sanitize_text(cv_record.get("summary_text"), 4000)
        raw_text_length = max(0, int(cv_record.get("raw_text_length") or 0))

        params = {
            "cv_id": clean_cv_id,
            "user_id": clean_user_id,
            "original_filename": clean_filename,
            "stored_path": clean_stored_path,
            "content_type": _sanitize_text(cv_record.get("content_type"), 128),
            "file_size": max(0, int(cv_record.get("file_size") or 0)),
            "sha256": _sanitize_text(cv_record.get("sha256"), 64),
            "inferred_role": str(cv_record.get("inferred_role") or "").replace("\x00", ""),
            "inferred_level": str(cv_record.get("inferred_level") or "").replace("\x00", ""),
            "skills": skills_text,
            "embedding": embedding_param,
            "locations": locations_list,
            "experience_years": experience_years,
            "summary_text": summary_text,
            "raw_text_length": raw_text_length,
        }
        sql = """
            INSERT INTO user_cvs (
                cv_id, user_id, original_filename, stored_path, content_type,
                file_size, sha256, inferred_role, inferred_level, skills,
                embedding, locations, experience_years, summary_text, raw_text_length, uploaded_at
            ) VALUES (
                %(cv_id)s, %(user_id)s, %(original_filename)s, %(stored_path)s, %(content_type)s,
                %(file_size)s, %(sha256)s, %(inferred_role)s, %(inferred_level)s, %(skills)s,
                %(embedding)s, %(locations)s, %(experience_years)s, %(summary_text)s, %(raw_text_length)s, CURRENT_TIMESTAMP
            )
            ON CONFLICT (cv_id) DO UPDATE SET
                original_filename = EXCLUDED.original_filename,
                stored_path = EXCLUDED.stored_path,
                content_type = EXCLUDED.content_type,
                file_size = EXCLUDED.file_size,
                sha256 = EXCLUDED.sha256,
                inferred_role = EXCLUDED.inferred_role,
                inferred_level = EXCLUDED.inferred_level,
                skills = EXCLUDED.skills,
                embedding = COALESCE(EXCLUDED.embedding, user_cvs.embedding),
                locations = EXCLUDED.locations,
                experience_years = EXCLUDED.experience_years,
                summary_text = EXCLUDED.summary_text,
                raw_text_length = EXCLUDED.raw_text_length;
        """
        with self._get_connection(statement_timeout_ms=5000, register_vec=True) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
        return clean_cv_id

    def update_user_cv_profile(
        self,
        cv_id: str,
        inferred_role: str = "",
        inferred_level: str = "",
        skills: Optional[Union[str, List[str]]] = None,
        locations: Optional[List[str]] = None,
        experience_years: Optional[float] = None,
        summary_text: str = "",
        raw_text_length: int = 0,
        embedding: Optional[List[float]] = None,
        touch_uploaded_at: bool = True,
    ) -> bool:
        """Update CV profile metadata and optionally backfill embedding and touch uploaded_at."""
        if not isinstance(cv_id, str):
            return False
        clean_cv_id = _sanitize_text(cv_id, 64)
        if not clean_cv_id:
            return False

        coerced_embedding = _coerce_vector(embedding)
        embedding_param = Vector(coerced_embedding) if coerced_embedding is not None else None
        skills_param = _normalize_skills_text(skills) if skills is not None else None
        locations_param = _normalize_locations_list(locations) if locations is not None else None
        exp_param = _normalize_experience_years(experience_years)
        clean_summary = _sanitize_text(summary_text, 4000)
        clean_raw_len = max(0, int(raw_text_length or 0))

        uploaded_at_clause = ", uploaded_at = CURRENT_TIMESTAMP" if touch_uploaded_at else ""
        sql = f"""
            UPDATE user_cvs SET
                inferred_role = COALESCE(NULLIF(%(inferred_role)s, ''), inferred_role),
                inferred_level = COALESCE(NULLIF(%(inferred_level)s, ''), inferred_level),
                skills = COALESCE(NULLIF(%(skills)s, ''), skills),
                locations = COALESCE(%(locations)s, locations),
                experience_years = COALESCE(%(experience_years)s, experience_years),
                summary_text = COALESCE(NULLIF(%(summary_text)s, ''), summary_text),
                raw_text_length = CASE WHEN %(raw_text_length)s > 0 THEN %(raw_text_length)s ELSE raw_text_length END,
                embedding = COALESCE(%(embedding)s, embedding)
                {uploaded_at_clause}
            WHERE cv_id = %(cv_id)s;
        """
        params = {
            "cv_id": clean_cv_id,
            "inferred_role": str(inferred_role or "").replace("\x00", ""),
            "inferred_level": str(inferred_level or "").replace("\x00", ""),
            "skills": skills_param,
            "locations": locations_param,
            "experience_years": exp_param,
            "summary_text": clean_summary,
            "raw_text_length": clean_raw_len,
            "embedding": embedding_param,
        }
        with self._get_connection(statement_timeout_ms=5000, register_vec=True) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return bool(cur.rowcount and cur.rowcount > 0)

    def list_user_cvs(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """List lightweight CV metadata for a user ordered by uploaded_at DESC (without vector floats)."""
        if not isinstance(user_id, str):
            return []
        clean_user_id = _sanitize_text(user_id, 128)
        if not clean_user_id:
            return []
        safe_limit = max(1, min(int(limit), 200))

        with self._get_connection(statement_timeout_ms=5000, register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT cv_id, user_id, original_filename, stored_path, content_type, "
                    "file_size, sha256, inferred_role, inferred_level, skills, "
                    "locations, experience_years, summary_text, raw_text_length, "
                    "(embedding IS NOT NULL) AS has_embedding, uploaded_at "
                    "FROM user_cvs WHERE user_id = %s "
                    "ORDER BY uploaded_at DESC LIMIT %s;",
                    (clean_user_id, safe_limit),
                )
                columns = [desc[0] for desc in cur.description]
                return [_normalize_cv_row(dict(zip(columns, row))) for row in cur.fetchall()]

    def get_user_cv(self, cv_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single CV metadata/profile/embedding record by cv_id, or None."""
        if not isinstance(cv_id, str):
            return None
        clean_cv_id = _sanitize_text(cv_id, 64)
        if not clean_cv_id:
            return None

        with self._get_connection(statement_timeout_ms=5000, register_vec=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT cv_id, user_id, original_filename, stored_path, content_type, "
                    "file_size, sha256, inferred_role, inferred_level, skills, "
                    "locations, experience_years, summary_text, raw_text_length, "
                    "embedding, uploaded_at "
                    "FROM user_cvs WHERE cv_id = %s;",
                    (clean_cv_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                columns = [desc[0] for desc in cur.description]
                return _normalize_cv_row(dict(zip(columns, row)))

    def find_user_cv_by_sha256(self, user_id: str, sha256: str) -> Optional[Dict[str, Any]]:
        """Return latest matching CV metadata/profile/embedding row for (user_id, sha256), or None."""
        if not isinstance(user_id, str) or not isinstance(sha256, str):
            return None
        clean_user_id = _sanitize_text(user_id, 128)
        clean_sha256 = _sanitize_text(sha256, 64, lower=True)
        if not clean_user_id or not clean_sha256:
            return None

        with self._get_connection(statement_timeout_ms=5000, register_vec=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT cv_id, user_id, original_filename, stored_path, content_type, "
                    "file_size, sha256, inferred_role, inferred_level, skills, "
                    "locations, experience_years, summary_text, raw_text_length, "
                    "embedding, uploaded_at "
                    "FROM user_cvs WHERE user_id = %s AND sha256 = %s "
                    "ORDER BY uploaded_at DESC LIMIT 1;",
                    (clean_user_id, clean_sha256),
                )
                row = cur.fetchone()
                if not row:
                    return None
                columns = [desc[0] for desc in cur.description]
                return _normalize_cv_row(dict(zip(columns, row)))

    def get_latest_user_cv(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Return the most recently uploaded CV record (with profile & embedding) for user_id, or None."""
        if not isinstance(user_id, str):
            return None
        clean_user_id = _sanitize_text(user_id, 128)
        if not clean_user_id:
            return None

        with self._get_connection(statement_timeout_ms=5000, register_vec=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT cv_id, user_id, original_filename, stored_path, content_type, "
                    "file_size, sha256, inferred_role, inferred_level, skills, "
                    "locations, experience_years, summary_text, raw_text_length, "
                    "embedding, uploaded_at "
                    "FROM user_cvs WHERE user_id = %s "
                    "ORDER BY uploaded_at DESC LIMIT 1;",
                    (clean_user_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                columns = [desc[0] for desc in cur.description]
                return _normalize_cv_row(dict(zip(columns, row)))

    def count_user_cvs(self, user_id: str) -> int:
        """Return count of persisted CV rows in user_cvs for user_id."""
        if not isinstance(user_id, str):
            return 0
        clean_user_id = _sanitize_text(user_id, 128)
        if not clean_user_id:
            return 0

        with self._get_connection(statement_timeout_ms=5000, register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM user_cvs WHERE user_id = %s;",
                    (clean_user_id,),
                )
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def query_knn_cosine(
        self,
        query_vector: List[float],
        top_k: int = 10,
        level: Optional[Union[str, List[str]]] = None,
        locations: Optional[Union[str, List[str]]] = None,
        platforms: Optional[Union[str, List[str]]] = None,
        strict_filters: bool = True,
        status: str = "RECRUITING",
    ) -> List[Dict[str, Any]]:
        """KNN search using cosine distance (<=>) with status, location, level, and platform filters."""
        normalized_status = normalize_job_status(status)

        base_clauses = ["embedding IS NOT NULL"]
        if normalized_status == "RECRUITING":
            base_clauses.append("is_closed = 0")
        elif normalized_status == "EXPIRED":
            base_clauses.append("is_closed = 1")

        where_clauses = list(base_clauses)
        params: Dict[str, Any] = {
            "query_vector": query_vector,
            "top_k": top_k,
        }

        # 1. Level filter (exact LIKE match on job_level only; no synonym or title expansion)
        if isinstance(level, str) and level.strip():
            level_list = [lv.strip() for lv in level.split(",") if lv.strip()]
        elif isinstance(level, list):
            level_list = [str(lv).strip() for lv in level if str(lv).strip()]
        else:
            level_list = []

        if len(level_list) == 1:
            params["level_pattern"] = f"%{level_list[0]}%"
            where_clauses.append("job_level LIKE %(level_pattern)s")
        elif len(level_list) > 1:
            level_conditions = []
            for idx, lv in enumerate(level_list):
                key = f"level_pattern_{idx}"
                level_conditions.append(f"job_level LIKE %({key})s")
                params[key] = f"%{lv}%"
            where_clauses.append(f"({' OR '.join(level_conditions)})")

        # 2. Location filter (exact LIKE match on locations; no synonym expansion)
        if isinstance(locations, str) and locations.strip():
            loc_list = [l.strip() for l in locations.split(",") if l.strip()]
        elif isinstance(locations, list):
            loc_list = [str(l).strip() for l in locations if str(l).strip()]
        else:
            loc_list = []

        if loc_list:
            loc_conditions = []
            for idx, loc in enumerate(loc_list):
                key = f"loc_pattern_{idx}"
                loc_conditions.append(f"locations LIKE %({key})s")
                params[key] = f"%{loc}%"
            where_clauses.append(f"({' OR '.join(loc_conditions)})")

        # 3. Platform filter (exact LIKE match on jobs.source; "all" searches all platforms)
        if isinstance(platforms, str) and platforms.strip():
            plat_list = [p.strip() for p in platforms.split(",") if p.strip()]
        elif isinstance(platforms, list):
            plat_list = [str(p).strip() for p in platforms if str(p).strip()]
        else:
            plat_list = []

        if any(p.lower() == "all" for p in plat_list):
            plat_list = []

        if plat_list:
            plat_conditions = []
            for idx, plat in enumerate(plat_list):
                key = f"plat_pattern_{idx}"
                plat_conditions.append(f"source LIKE %({key})s")
                params[key] = f"%{plat}%"
            where_clauses.append(f"({' OR '.join(plat_conditions)})")

        where_sql = " AND ".join(where_clauses)
        sql = f"""
            SELECT id, source, original_id, url, title, company_name, locations, skills,
                   salary_raw, salary_min, salary_max, salary_currency, experience,
                   job_level, role_category, is_closed, expired_date,
                   description_text, requirements_text,
                   1 - (embedding <=> %(query_vector)s::vector) AS similarity
            FROM jobs
            WHERE {where_sql}
            ORDER BY embedding <=> %(query_vector)s::vector
            LIMIT %(top_k)s;
        """
        with self._get_connection(statement_timeout_ms=5000) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description]
                results = [dict(zip(columns, row)) for row in cur.fetchall()]

            has_any_filter = bool(level_list or loc_list or plat_list)
            # Graceful fallback: preserve status filter so EXPIRED never leaks into RECRUITING (or vice versa)
            if not strict_filters and len(results) < top_k and has_any_filter:
                existing_ids = {r["id"] for r in results}
                fallback_where_sql = " AND ".join(base_clauses)
                fallback_sql = f"""
                    SELECT id, source, original_id, url, title, company_name, locations, skills,
                           salary_raw, salary_min, salary_max, salary_currency, experience,
                           job_level, role_category, is_closed, expired_date,
                           description_text, requirements_text,
                           1 - (embedding <=> %(query_vector)s::vector) AS similarity
                    FROM jobs
                    WHERE {fallback_where_sql}
                    ORDER BY embedding <=> %(query_vector)s::vector
                    LIMIT %(fetch_limit)s;
                """
                with conn.cursor() as cur:
                    cur.execute(fallback_sql, {"query_vector": query_vector, "fetch_limit": top_k * 2})
                    cols = [desc[0] for desc in cur.description]
                    for row in cur.fetchall():
                        item = dict(zip(cols, row))
                        if item["id"] not in existing_ids:
                            results.append(item)
                            existing_ids.add(item["id"])
                            if len(results) >= top_k:
                                break

        return results[:top_k]

    def get_filter_options(self, status: str = "RECRUITING") -> Dict[str, Any]:
        """Return live filter options and job counts directly from PostgreSQL."""
        normalized_status = normalize_job_status(status)
        status_where = ""
        if normalized_status == "RECRUITING":
            status_where = "WHERE is_closed = 0"
        elif normalized_status == "EXPIRED":
            status_where = "WHERE is_closed = 1"

        with self._get_connection(statement_timeout_ms=5000) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting_count,
                        COUNT(*) FILTER (WHERE is_closed = 1) AS expired_count,
                        COUNT(*) AS total_count
                    FROM jobs;
                    """
                )
                s_row = cur.fetchone()
                statuses = {
                    "RECRUITING": int(s_row[0] or 0) if s_row else 0,
                    "EXPIRED": int(s_row[1] or 0) if s_row else 0,
                    "ALL": int(s_row[2] or 0) if s_row else 0,
                }

                cur.execute(
                    f"""
                    SELECT source, COUNT(*)
                    FROM jobs
                    {status_where}
                    GROUP BY source
                    ORDER BY COUNT(*) DESC, source ASC;
                    """
                )
                platforms = [{"value": row[0], "count": int(row[1])} for row in cur.fetchall() if row[0]]

                cur.execute(
                    f"""
                    SELECT job_level, COUNT(*)
                    FROM jobs
                    {status_where}
                    GROUP BY job_level
                    ORDER BY COUNT(*) DESC, job_level ASC;
                    """
                )
                levels = [{"value": row[0], "count": int(row[1])} for row in cur.fetchall() if row[0]]

                locations: List[Dict[str, Any]] = []
                for canonical in CANONICAL_LOCATIONS:
                    combined_where = (
                        f"{status_where} AND locations LIKE %(p)s"
                        if status_where
                        else "WHERE locations LIKE %(p)s"
                    )
                    cur.execute(f"SELECT COUNT(*) FROM jobs {combined_where};", {"p": f"%{canonical}%"})
                    cnt = int(cur.fetchone()[0] or 0)
                    locations.append({"value": canonical, "count": cnt})

        return {
            "status_filter": normalized_status,
            "statuses": statuses,
            "platforms": platforms,
            "levels": levels,
            "locations": locations,
        }

    def get_crawl_summary(
        self,
        status: str = "ALL",
        configured_platforms: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Return rich summary-only aggregate crawl analytics directly from PostgreSQL."""
        normalized_status = normalize_job_status(status)
        if configured_platforms is not None:
            platforms_list = list(
                dict.fromkeys(str(p).strip() for p in configured_platforms if str(p).strip())
            )
        else:
            platforms_list = list(CONFIGURED_PLATFORMS)

        if normalized_status == "RECRUITING":
            status_where = "WHERE is_closed = 0"
            status_cond = "is_closed = 0"
        elif normalized_status == "EXPIRED":
            status_where = "WHERE is_closed = 1"
            status_cond = "is_closed = 1"
        else:
            status_where = ""
            status_cond = "TRUE"

        def _pct(cnt: int, denom: int) -> float:
            return round((cnt / denom) * 100.0, 1) if denom > 0 else 0.0

        with self._get_connection(statement_timeout_ms=10000, register_vec=False) as conn:
            with conn.cursor() as cur:
                # 1. Global overview across all statuses
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS total_jobs,
                        COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting_jobs,
                        COUNT(*) FILTER (WHERE is_closed = 1) AS expired_jobs,
                        COUNT(*) FILTER (WHERE embedding IS NOT NULL) AS embedded_jobs,
                        COUNT(*) FILTER (WHERE embedding IS NULL) AS unembedded_jobs,
                        COUNT(DISTINCT NULLIF(TRIM(company_name), '')) AS total_companies,
                        COUNT(DISTINCT NULLIF(TRIM(source), '')) AS active_platforms
                    FROM jobs;
                    """
                )
                ov_row = cur.fetchone() or (0, 0, 0, 0, 0, 0, 0)
                total_jobs = int(ov_row[0] or 0)
                recruiting_jobs = int(ov_row[1] or 0)
                expired_jobs = int(ov_row[2] or 0)
                embedded_jobs = int(ov_row[3] or 0)
                unembedded_jobs = int(ov_row[4] or 0)
                total_companies = int(ov_row[5] or 0)
                active_platforms = int(ov_row[6] or 0)
                overview = {
                    "total_jobs": total_jobs,
                    "recruiting_jobs": recruiting_jobs,
                    "expired_jobs": expired_jobs,
                    "embedded_jobs": embedded_jobs,
                    "unembedded_jobs": unembedded_jobs,
                    "embedding_coverage_pct": _pct(embedded_jobs, total_jobs),
                    "total_companies": total_companies,
                    "active_platforms": active_platforms,
                    "configured_platforms": len(platforms_list),
                }

                # 2. Freshness & data completeness (scoped to status_filter)
                cur.execute(
                    f"""
                    SELECT
                        COUNT(*) AS scoped_total,
                        MIN(crawled_ts) AS earliest_crawled_at,
                        MAX(crawled_ts) AS latest_crawled_at,
                        MAX(embedded_at) FILTER (WHERE embedding IS NOT NULL) AS latest_embedded_at,
                        COUNT(*) FILTER (WHERE crawled_ts >= NOW() - INTERVAL '1 hour') AS crawled_last_1h,
                        COUNT(*) FILTER (WHERE crawled_ts >= NOW() - INTERVAL '24 hours') AS crawled_last_24h,
                        COUNT(*) FILTER (WHERE crawled_ts >= NOW() - INTERVAL '7 days') AS crawled_last_7d,
                        COUNT(*) FILTER (WHERE crawled_ts >= NOW() - INTERVAL '30 days') AS crawled_last_30d,
                        COUNT(*) FILTER (WHERE COALESCE(salary_min, 0) > 0 OR COALESCE(salary_max, 0) > 0) AS with_salary_numeric,
                        COUNT(*) FILTER (WHERE salary_is_negotiable = 1) AS with_negotiable_salary,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(description_text, ''))) > 0) AS with_description,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(requirements_text, ''))) > 0) AS with_requirements,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(skills, ''))) > 0) AS with_skills,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(posted_date, ''))) > 0) AS with_posted_date,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(expired_date, ''))) > 0) AS with_expired_date,
                        COUNT(*) FILTER (WHERE LENGTH(TRIM(COALESCE(company_logo, ''))) > 0) AS with_company_logo
                    FROM (
                        SELECT
                            embedding,
                            embedded_at,
                            salary_min,
                            salary_max,
                            salary_is_negotiable,
                            description_text,
                            requirements_text,
                            skills,
                            posted_date,
                            expired_date,
                            company_logo,
                            {_SAFE_CRAWLED_TS_SQL} AS crawled_ts
                        FROM jobs
                        {status_where}
                    ) scoped;
                    """
                )
                fc_row = cur.fetchone() or (0, None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                scoped_total = int(fc_row[0] or 0)

                # 3. Daily crawl trend (last 7 UTC dates with rows, chronological ASC)
                cur.execute(
                    f"""
                    SELECT day_utc, total, recruiting, expired
                    FROM (
                        SELECT
                            TO_CHAR(crawled_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS day_utc,
                            COUNT(*) AS total,
                            COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting,
                            COUNT(*) FILTER (WHERE is_closed = 1) AS expired
                        FROM (
                            SELECT is_closed, {_SAFE_CRAWLED_TS_SQL} AS crawled_ts
                            FROM jobs
                            {status_where}
                        ) t
                        WHERE crawled_ts IS NOT NULL
                        GROUP BY day_utc
                        ORDER BY day_utc DESC
                        LIMIT 7
                    ) recent
                    ORDER BY day_utc ASC;
                    """
                )
                daily_crawl_trend = [
                    {
                        "date": str(r[0]),
                        "total": int(r[1] or 0),
                        "recruiting": int(r[2] or 0),
                        "expired": int(r[3] or 0),
                    }
                    for r in cur.fetchall()
                ]

                freshness = {
                    "earliest_crawled_at": _format_iso_utc(fc_row[1]),
                    "latest_crawled_at": _format_iso_utc(fc_row[2]),
                    "latest_embedded_at": _format_iso_utc(fc_row[3]),
                    "crawled_last_1h": int(fc_row[4] or 0),
                    "crawled_last_24h": int(fc_row[5] or 0),
                    "crawled_last_7d": int(fc_row[6] or 0),
                    "crawled_last_30d": int(fc_row[7] or 0),
                    "daily_crawl_trend": daily_crawl_trend,
                }

                completeness_fields = (
                    ("with_salary_numeric", int(fc_row[8] or 0)),
                    ("with_negotiable_salary", int(fc_row[9] or 0)),
                    ("with_description", int(fc_row[10] or 0)),
                    ("with_requirements", int(fc_row[11] or 0)),
                    ("with_skills", int(fc_row[12] or 0)),
                    ("with_posted_date", int(fc_row[13] or 0)),
                    ("with_expired_date", int(fc_row[14] or 0)),
                    ("with_company_logo", int(fc_row[15] or 0)),
                )
                data_completeness = {
                    name: {"count": cnt, "pct": _pct(cnt, scoped_total)}
                    for name, cnt in completeness_fields
                }

                # 4. Salary stats by currency (scoped to status_filter)
                cur.execute(
                    f"""
                    SELECT
                        UPPER(TRIM(salary_currency)) AS currency,
                        COUNT(*) AS job_count,
                        MIN(CASE
                            WHEN COALESCE(salary_min, 0) > 0 AND COALESCE(salary_max, 0) > 0 THEN LEAST(salary_min, salary_max)
                            WHEN COALESCE(salary_min, 0) > 0 THEN salary_min
                            ELSE salary_max
                        END) AS min_salary,
                        MAX(CASE
                            WHEN COALESCE(salary_min, 0) > 0 AND COALESCE(salary_max, 0) > 0 THEN GREATEST(salary_min, salary_max)
                            WHEN COALESCE(salary_max, 0) > 0 THEN salary_max
                            ELSE salary_min
                        END) AS max_salary,
                        AVG(salary_min) FILTER (WHERE COALESCE(salary_min, 0) > 0) AS avg_min_salary,
                        AVG(salary_max) FILTER (WHERE COALESCE(salary_max, 0) > 0) AS avg_max_salary
                    FROM jobs
                    WHERE {status_cond}
                      AND (COALESCE(salary_min, 0) > 0 OR COALESCE(salary_max, 0) > 0)
                      AND LENGTH(TRIM(COALESCE(salary_currency, ''))) > 0
                    GROUP BY UPPER(TRIM(salary_currency))
                    ORDER BY job_count DESC, currency ASC;
                    """
                )
                salary_stats = [
                    {
                        "currency": str(r[0]),
                        "job_count": int(r[1] or 0),
                        "min_salary": round(float(r[2]), 2),
                        "max_salary": round(float(r[3]), 2),
                        "avg_min_salary": round(float(r[4]), 2) if r[4] is not None else None,
                        "avg_max_salary": round(float(r[5]), 2) if r[5] is not None else None,
                    }
                    for r in cur.fetchall()
                ]

                # 5. Breakdown by platform (includes all configured_platforms + any extra DB sources)
                cur.execute(
                    f"""
                    SELECT
                        TRIM(source) AS platform,
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting,
                        COUNT(*) FILTER (WHERE is_closed = 1) AS expired,
                        COUNT(*) FILTER (WHERE embedding IS NOT NULL) AS embedded,
                        COUNT(*) FILTER (WHERE crawled_ts >= NOW() - INTERVAL '24 hours') AS crawled_last_24h,
                        MAX(crawled_ts) AS latest_crawled_at
                    FROM (
                        SELECT source, is_closed, embedding, {_SAFE_CRAWLED_TS_SQL} AS crawled_ts
                        FROM jobs
                        {status_where}
                    ) t
                    WHERE LENGTH(TRIM(COALESCE(source, ''))) > 0
                    GROUP BY TRIM(source);
                    """
                )
                platform_map: Dict[str, Dict[str, Any]] = {
                    plat: {
                        "platform": plat,
                        "total": 0,
                        "recruiting": 0,
                        "expired": 0,
                        "embedded": 0,
                        "crawled_last_24h": 0,
                        "latest_crawled_at": None,
                    }
                    for plat in platforms_list
                }
                for r in cur.fetchall():
                    plat_name = str(r[0])
                    platform_map[plat_name] = {
                        "platform": plat_name,
                        "total": int(r[1] or 0),
                        "recruiting": int(r[2] or 0),
                        "expired": int(r[3] or 0),
                        "embedded": int(r[4] or 0),
                        "crawled_last_24h": int(r[5] or 0),
                        "latest_crawled_at": _format_iso_utc(r[6]),
                    }
                by_platform = sorted(
                    platform_map.values(),
                    key=lambda item: (-item["total"], item["platform"]),
                )

                # 6. Breakdown by job level (scoped to status_filter)
                cur.execute(
                    f"""
                    SELECT
                        COALESCE(NULLIF(TRIM(job_level), ''), 'Unspecified') AS level_val,
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting,
                        COUNT(*) FILTER (WHERE is_closed = 1) AS expired
                    FROM jobs
                    {status_where}
                    GROUP BY 1
                    ORDER BY total DESC, level_val ASC;
                    """
                )
                by_level = [
                    {
                        "value": str(r[0]),
                        "total": int(r[1] or 0),
                        "recruiting": int(r[2] or 0),
                        "expired": int(r[3] or 0),
                    }
                    for r in cur.fetchall()
                ]

                # 7. Breakdown by canonical location (exact LIKE on 9 CANONICAL_LOCATIONS, single scan)
                loc_selects: List[str] = []
                loc_params: Dict[str, Any] = {}
                for idx, canonical in enumerate(CANONICAL_LOCATIONS):
                    key = f"loc_{idx}"
                    loc_params[key] = f"%{canonical}%"
                    loc_selects.append(
                        f"COUNT(*) FILTER (WHERE locations LIKE %({key})s), "
                        f"COUNT(*) FILTER (WHERE locations LIKE %({key})s AND is_closed = 0), "
                        f"COUNT(*) FILTER (WHERE locations LIKE %({key})s AND is_closed = 1)"
                    )
                cur.execute(f"SELECT {', '.join(loc_selects)} FROM jobs {status_where};", loc_params)
                loc_row = cur.fetchone()
                by_location: List[Dict[str, Any]] = []
                for idx, canonical in enumerate(CANONICAL_LOCATIONS):
                    base = idx * 3
                    by_location.append(
                        {
                            "value": canonical,
                            "total": int(loc_row[base] or 0) if loc_row else 0,
                            "recruiting": int(loc_row[base + 1] or 0) if loc_row else 0,
                            "expired": int(loc_row[base + 2] or 0) if loc_row else 0,
                        }
                    )

                # 8. Breakdown by role category (top 20 non-empty)
                cur.execute(
                    f"""
                    SELECT TRIM(role_category) AS val, COUNT(*) AS cnt
                    FROM jobs
                    WHERE {status_cond} AND LENGTH(TRIM(COALESCE(role_category, ''))) > 0
                    GROUP BY TRIM(role_category)
                    ORDER BY cnt DESC, val ASC
                    LIMIT 20;
                    """
                )
                by_role_category = [{"value": str(r[0]), "count": int(r[1] or 0)} for r in cur.fetchall()]

                # 9. Breakdown by employment type (top 15 non-empty)
                cur.execute(
                    f"""
                    SELECT TRIM(employment_type) AS val, COUNT(*) AS cnt
                    FROM jobs
                    WHERE {status_cond} AND LENGTH(TRIM(COALESCE(employment_type, ''))) > 0
                    GROUP BY TRIM(employment_type)
                    ORDER BY cnt DESC, val ASC
                    LIMIT 15;
                    """
                )
                by_employment_type = [{"value": str(r[0]), "count": int(r[1] or 0)} for r in cur.fetchall()]

                # 10. Top 15 companies
                cur.execute(
                    f"""
                    SELECT
                        TRIM(company_name) AS company_name,
                        COUNT(*) FILTER (WHERE is_closed = 0) AS recruiting_jobs,
                        COUNT(*) AS total_jobs
                    FROM jobs
                    WHERE {status_cond} AND LENGTH(TRIM(COALESCE(company_name, ''))) > 0
                    GROUP BY TRIM(company_name)
                    ORDER BY total_jobs DESC, recruiting_jobs DESC, company_name ASC
                    LIMIT 15;
                    """
                )
                top_companies = [
                    {
                        "company_name": str(r[0]),
                        "recruiting_jobs": int(r[1] or 0),
                        "total_jobs": int(r[2] or 0),
                    }
                    for r in cur.fetchall()
                ]

                # 11. Top 25 comma-separated skills (case-preserved by most common casing)
                cur.execute(
                    f"""
                    WITH raw_skills AS (
                        SELECT TRIM(s) AS skill_raw
                        FROM jobs, LATERAL UNNEST(STRING_TO_ARRAY(COALESCE(skills, ''), ',')) AS s
                        WHERE {status_cond} AND LENGTH(TRIM(COALESCE(skills, ''))) > 0
                    ),
                    cleaned AS (
                        SELECT skill_raw, LOWER(skill_raw) AS skill_key
                        FROM raw_skills
                        WHERE LENGTH(skill_raw) > 0
                    ),
                    ranked_casing AS (
                        SELECT
                            skill_key,
                            skill_raw,
                            ROW_NUMBER() OVER (
                                PARTITION BY skill_key
                                ORDER BY COUNT(*) DESC, skill_raw ASC
                            ) AS rn
                        FROM cleaned
                        GROUP BY skill_key, skill_raw
                    ),
                    totals AS (
                        SELECT skill_key, COUNT(*) AS total_cnt
                        FROM cleaned
                        GROUP BY skill_key
                    )
                    SELECT r.skill_raw, t.total_cnt
                    FROM totals t
                    JOIN ranked_casing r ON r.skill_key = t.skill_key AND r.rn = 1
                    ORDER BY t.total_cnt DESC, r.skill_raw ASC
                    LIMIT 25;
                    """
                )
                top_skills = [{"skill": str(r[0]), "count": int(r[1] or 0)} for r in cur.fetchall()]

        return {
            "generated_at": _format_iso_utc(datetime.now(timezone.utc)),
            "status_filter": normalized_status,
            "overview": overview,
            "freshness": freshness,
            "data_completeness": data_completeness,
            "salary_stats": salary_stats,
            "by_platform": by_platform,
            "by_level": by_level,
            "by_location": by_location,
            "by_role_category": by_role_category,
            "by_employment_type": by_employment_type,
            "top_companies": top_companies,
            "top_skills": top_skills,
        }
