import logging
import os
from typing import List, Dict, Any, Union, Tuple, Set, Optional
import psycopg
from pgvector.psycopg import register_vector

logger = logging.getLogger(__name__)

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_DB = os.getenv("PG_DB", "crawljd")
PG_USER = os.getenv("PG_USER", "crawljd")
PG_PASSWORD = os.getenv("PG_PASSWORD", "crawljd_secret")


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
        self.conn_info = (
            f"host={host} port={port} dbname={dbname} user={user} password={password}"
        )
        self.dim = dim
        self._init_db()

    def _get_connection(self) -> psycopg.Connection:
        conn = psycopg.connect(self.conn_info, autocommit=True)
        register_vector(conn)
        return conn

    def _init_db(self) -> None:
        """Initialize pgvector extension and jobs table."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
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
                # Auto-upgrade vector dimension if changed
                cur.execute("""
                    SELECT atttypmod FROM pg_attribute 
                    WHERE attrelid = 'jobs'::regclass AND attname = 'embedding';
                """)
                row = cur.fetchone()
                if row and row[0] != self.dim and row[0] != -1:
                    cur.execute("DROP INDEX IF EXISTS idx_jobs_embedding_hnsw;")
                    cur.execute("UPDATE jobs SET embedding = NULL;")
                    cur.execute(f"ALTER TABLE jobs ALTER COLUMN embedding TYPE vector({self.dim});")

                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_source ON jobs (source);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_role ON jobs (role_category);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_level ON jobs (job_level);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_closed ON jobs (is_closed);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);")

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

            row = {
                "id": str(d.get("id")),
                "source": d.get("source", "unknown"),
                "original_id": str(d.get("original_id", "")),
                "url": d.get("url", ""),
                "title": d.get("title", ""),
                "company_name": d.get("company_name", ""),
                "company_logo": d.get("company_logo", ""),
                "locations": loc_val,
                "salary_raw": d.get("salary_raw", ""),
                "salary_currency": d.get("salary_currency", "VND"),
                "salary_min": d.get("salary_min"),
                "salary_max": d.get("salary_max"),
                "salary_is_negotiable": int(d.get("salary_is_negotiable", 0)),
                "skills": skills_val,
                "job_level": d.get("job_level", ""),
                "employment_type": d.get("employment_type", ""),
                "experience": d.get("experience", ""),
                "role_category": d.get("role_category", ""),
                "is_closed": int(d.get("is_closed", 0)),
                "description_text": d.get("description_text", ""),
                "description_html": d.get("description_html", ""),
                "requirements_text": d.get("requirements_text", ""),
                "benefits": str(d.get("benefits", "")),
                "posted_date": d.get("posted_date", ""),
                "expired_date": d.get("expired_date", ""),
                "crawled_at": str(d.get("crawled_at", "")),
                "embedding_text": emb_text or "",
                "embedding": vector,
            }
            rows.append(row)

        with self._get_connection() as conn:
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

    def query_knn_cosine(
        self,
        query_vector: List[float],
        top_k: int = 10,
        level: Optional[str] = None,
        locations: Optional[Union[str, List[str]]] = None,
    ) -> List[Dict[str, Any]]:
        """KNN search using cosine distance (<=>) with optional level and location filters."""
        where_clauses = ["embedding IS NOT NULL"]
        params: Dict[str, Any] = {
            "query_vector": query_vector,
            "top_k": top_k,
        }

        # 1. Level filter (checks job_level or title keywords)
        if level and level.strip():
            params["level_pattern"] = f"%{level.strip()}%"
            where_clauses.append("(job_level ILIKE %(level_pattern)s OR title ILIKE %(level_pattern)s)")

        # 2. Location filter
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
                loc_conditions.append(f"locations ILIKE %({key})s")
                params[key] = f"%{loc}%"
            where_clauses.append(f"({' OR '.join(loc_conditions)})")

        where_sql = " AND ".join(where_clauses)
        sql = f"""
            SELECT id, source, original_id, url, title, company_name, locations, skills,
                   salary_raw, salary_min, salary_max, salary_currency, experience,
                   job_level, role_category, description_text, requirements_text,
                   1 - (embedding <=> %(query_vector)s::vector) AS similarity
            FROM jobs
            WHERE {where_sql}
            ORDER BY embedding <=> %(query_vector)s::vector
            LIMIT %(top_k)s;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description]
                results = [dict(zip(columns, row)) for row in cur.fetchall()]

        # Graceful fallback: if strict filter has fewer matches than top_k, supplement with general KNN matches
        if len(results) < top_k and (level or loc_list):
            existing_ids = {r["id"] for r in results}
            fallback_sql = """
                SELECT id, source, original_id, url, title, company_name, locations, skills,
                       salary_raw, salary_min, salary_max, salary_currency, experience,
                       job_level, role_category, description_text, requirements_text,
                       1 - (embedding <=> %(query_vector)s::vector) AS similarity
                FROM jobs
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %(query_vector)s::vector
                LIMIT %(fetch_limit)s;
            """
            with self._get_connection() as conn:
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
