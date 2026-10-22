import logging
from typing import List, Dict, Any, Union, Tuple, Set, Optional
import psycopg
from pgvector.psycopg import register_vector

from crawler.config import PG_HOST, PG_PORT, PG_DB, PG_USER, PG_PASSWORD
from crawler.models.job import JobPosting

logger = logging.getLogger(__name__)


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
                cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_jobs_closed ON jobs (is_closed);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);")

    def save_batch(
        self,
        records: List[Tuple[Union[Dict[str, Any], JobPosting], List[float], str]],
    ) -> int:
        """Upsert a batch of jobs with embeddings and embedding_text."""
        if not records:
            return 0

        insert_sql = """
            INSERT INTO jobs (
                id, source, original_id, url, title, company_name, company_logo,
                locations, salary_raw, salary_currency, salary_min, salary_max,
                salary_is_negotiable, skills, job_level, employment_type, experience,
                role_category, is_closed, description_text, description_html,
                requirements_text, benefits, posted_date, expired_date, crawled_at,
                embedding_text, embedding, embedded_at
            ) VALUES (
                %(id)s, %(source)s, %(original_id)s, %(url)s, %(title)s, %(company_name)s, %(company_logo)s,
                %(locations)s, %(salary_raw)s, %(salary_currency)s, %(salary_min)s, %(salary_max)s,
                %(salary_is_negotiable)s, %(skills)s, %(job_level)s, %(employment_type)s, %(experience)s,
                %(role_category)s, %(is_closed)s, %(description_text)s, %(description_html)s,
                %(requirements_text)s, %(benefits)s, %(posted_date)s, %(expired_date)s, %(crawled_at)s,
                %(embedding_text)s, %(embedding)s, CURRENT_TIMESTAMP
            )
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                company_name = EXCLUDED.company_name,
                skills = EXCLUDED.skills,
                job_level = EXCLUDED.job_level,
                experience = EXCLUDED.experience,
                role_category = EXCLUDED.role_category,
                is_closed = EXCLUDED.is_closed,
                embedding_text = EXCLUDED.embedding_text,
                embedding = EXCLUDED.embedding,
                embedded_at = CURRENT_TIMESTAMP;
        """

        rows = []
        for job, vector, emb_text in records:
            if hasattr(job, "to_flat_dict"):
                d = job.to_flat_dict()
                d["description_html"] = job.description_html or ""
            else:
                d = dict(job)
                d.setdefault("description_html", "")

            # Ensure all required keys exist
            row = {
                "id": d["id"],
                "source": d["source"],
                "original_id": d.get("original_id", ""),
                "url": d.get("url", ""),
                "title": d.get("title", ""),
                "company_name": d.get("company_name", ""),
                "company_logo": d.get("company_logo", ""),
                "locations": d.get("locations", ""),
                "salary_raw": d.get("salary_raw", ""),
                "salary_currency": d.get("salary_currency", "VND"),
                "salary_min": d.get("salary_min"),
                "salary_max": d.get("salary_max"),
                "salary_is_negotiable": int(d.get("salary_is_negotiable", 0)),
                "skills": d.get("skills", ""),
                "job_level": d.get("job_level", ""),
                "employment_type": d.get("employment_type", ""),
                "experience": d.get("experience", ""),
                "role_category": d.get("role_category", ""),
                "is_closed": int(d.get("is_closed", 0)),
                "description_text": d.get("description_text", ""),
                "description_html": d.get("description_html", ""),
                "requirements_text": d.get("requirements_text", ""),
                "benefits": d.get("benefits", ""),
                "posted_date": d.get("posted_date", ""),
                "expired_date": d.get("expired_date", ""),
                "crawled_at": str(d.get("crawled_at", "")),
                "embedding_text": emb_text,
                "embedding": vector,
            }
            rows.append(row)

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(insert_sql, rows)

        return len(rows)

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

    def get_existing_ids(self) -> Set[str]:
        """Fetch all stored job IDs in Postgres."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM jobs;")
                return {row[0] for row in cur.fetchall()}

    def query_knn_cosine(
        self,
        query_vector: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """KNN search using cosine distance (<=>) returning top_k matches with similarity score."""
        sql = """
            SELECT id, source, original_id, url, title, company_name, locations, skills,
                   1 - (embedding <=> %(query_vector)s::vector) AS similarity
            FROM jobs
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %(query_vector)s::vector
            LIMIT %(top_k)s;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"query_vector": query_vector, "top_k": top_k})
                columns = [desc[0] for desc in cur.description]
                return [dict(zip(columns, row)) for row in cur.fetchall()]
