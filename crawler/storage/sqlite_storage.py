import sqlite3
from pathlib import Path
from typing import List, Optional, Dict, Set
from crawler.models.job import JobPosting


class SQLiteStorage:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    original_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    company_logo TEXT,
                    locations TEXT,
                    salary_raw TEXT,
                    salary_currency TEXT,
                    salary_min REAL,
                    salary_max REAL,
                    salary_is_negotiable INTEGER,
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
                    crawled_at TEXT NOT NULL
                )
            """)
            # Auto-migrate if columns missing in existing databases
            cursor = conn.execute("PRAGMA table_info(jobs)")
            cols = {row["name"] for row in cursor.fetchall()}
            if "role_category" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN role_category TEXT")
            if "is_closed" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN is_closed INTEGER DEFAULT 0")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs (source)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_crawled_at ON jobs (crawled_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_role_category ON jobs (role_category)")
            conn.commit()

    def save_job(self, job: JobPosting) -> None:
        """Upsert a single job posting."""
        d = job.to_flat_dict()
        d["description_html"] = job.description_html or ""
        columns = ", ".join(d.keys())
        placeholders = ", ".join("?" for _ in d)
        values = list(d.values())

        sql = f"""
            INSERT OR REPLACE INTO jobs ({columns})
            VALUES ({placeholders})
        """
        with self._get_connection() as conn:
            conn.execute(sql, values)
            conn.commit()

    def save_batch(self, jobs: List[JobPosting]) -> int:
        """Upsert a list of job postings in a single transaction."""
        if not jobs:
            return 0
        rows = []
        columns = None
        for job in jobs:
            d = job.to_flat_dict()
            d["description_html"] = job.description_html or ""
            if columns is None:
                columns = list(d.keys())
            rows.append(list(d.values()))

        cols_str = ", ".join(columns)
        placeholders = ", ".join("?" for _ in columns)
        sql = f"INSERT OR REPLACE INTO jobs ({cols_str}) VALUES ({placeholders})"

        with self._get_connection() as conn:
            conn.executemany(sql, rows)
            conn.commit()
        return len(jobs)

    def count_by_source(self) -> Dict[str, int]:
        """Returns job count grouped by source."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT source, COUNT(*) as count FROM jobs GROUP BY source")
            return {row["source"]: row["count"] for row in cursor.fetchall()}

    def count_by_role(self) -> Dict[str, int]:
        """Returns job count grouped by role category."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT COALESCE(NULLIF(role_category, ''), 'unclassified') as role, COUNT(*) as count FROM jobs GROUP BY role"
            )
            return {row["role"]: row["count"] for row in cursor.fetchall()}

    def get_existing_ids(self, source: Optional[str] = None) -> Set[str]:
        """Fetch all stored job IDs (optionally filtered by source)."""
        with self._get_connection() as conn:
            if source:
                cursor = conn.execute("SELECT id FROM jobs WHERE source = ?", (source,))
            else:
                cursor = conn.execute("SELECT id FROM jobs")
            return {row["id"] for row in cursor.fetchall()}

    def get_all_jobs(self, limit: Optional[int] = None, offset: int = 0) -> List[Dict]:
        """Fetch all stored job records as flat dicts."""
        with self._get_connection() as conn:
            query = "SELECT * FROM jobs ORDER BY crawled_at DESC"
            if limit is not None:
                query += f" LIMIT {limit} OFFSET {offset}"
            cursor = conn.execute(query)
            return [dict(row) for row in cursor.fetchall()]

