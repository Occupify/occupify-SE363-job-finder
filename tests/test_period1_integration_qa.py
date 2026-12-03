"""Stage 4 Live Integration & Stress QA Suite for Period 1.

Covers TEST_PLAN.md items against live PostgreSQL (pgvector) + Redis:
- T2-01: Schema migration & idempotency (jobs.expired_at, users, user_cvs + indexes)
- T2-02: users upsert semantics & 10-thread concurrency race safety
- T2-03: Live expiry sweep & 30-day retention pruning
- T2-04: Live pgvector KNN status filter & fallback isolation (RECRUITING/EXPIRED/ALL)
- T2-05: Live user_cvs + CVFileStorage round-trip with SHA-256 verification
- T4-01: Header injection, null bytes, UTF-8/emoji, 10 KB fuzzing & [DEFECT-QA-01] regression
- T4-02: Malformed date fuzzing in live expiry sweep
- T4-03: Outage resilience & [DEFECT-QA-02] / [DEFECT-QA-03] / CV download CRLF regressions

Hygiene invariant:
All test rows use qa_p1_* identifiers (plus explicit tracking for raw fuzz payloads) and are
deleted in fixture teardown so pre-existing local PostgreSQL data remains untouched.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Set

from fastapi.testclient import TestClient
import psycopg
import pytest
from starlette.requests import Request

import crawler.run_crawler as rc
from crawler.models.job import JobPosting
from crawler.scheduler import DailyCrawlerScheduler
import services.api_serving as api_mod
from services.storage.cv_storage import CVFileStorage
from services.storage.pgvector_storage import PgVectorStorage

def _load_local_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_local_dotenv()

# Deterministic reference timestamp strictly earlier than pre-existing 2026 local jobs
# so live sweep/prune tests never mutate or delete pre-existing local rows.
QA_REF_NOW = datetime(2020, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _pg_kwargs() -> Dict[str, Any]:
    return {
        "host": os.getenv("PG_HOST", "localhost"),
        "port": int(os.getenv("PG_PORT", "5432")),
        "dbname": os.getenv("PG_DB", "crawljd"),
        "user": os.getenv("PG_USER", "crawljd"),
        "password": os.getenv("PG_PASSWORD") or "crawljd_secret",
        "dim": 1024,
    }


def _make_unit_vector(dim: int = 1024, axis: int = 0) -> List[float]:
    vec = [0.0] * dim
    vec[axis] = 1.0
    return vec


def _make_near_vector(dim: int = 1024) -> List[float]:
    vec = [0.0] * dim
    vec[0] = math.sqrt(0.98)
    vec[1] = math.sqrt(0.02)
    return vec


def _make_job_dict(
    job_id: str,
    *,
    is_closed: int = 0,
    expired_date: str = "",
    locations: str = "Hà Nội",
    source: str = "qa_p1_src",
    title: str = "Senior Python Backend Engineer",
) -> Dict[str, Any]:
    return {
        "id": job_id,
        "source": source,
        "original_id": job_id,
        "url": f"https://qa.occupify.local/jobs/{job_id}",
        "title": title,
        "company_name": "QA Test Corp",
        "locations": locations,
        "skills": "Python, FastAPI, PostgreSQL",
        "job_level": "Senior",
        "role_category": "software",
        "is_closed": is_closed,
        "description_text": "QA live integration test posting",
        "requirements_text": "Python 3.12+",
        "posted_date": QA_REF_NOW.isoformat(),
        "expired_date": expired_date,
        "crawled_at": QA_REF_NOW.isoformat(),
    }


class _FastFakeEmbedder:
    dim = 1024

    def __init__(self, vec: List[float] | None = None):
        self._vec = vec if vec is not None else _make_unit_vector(1024, 0)

    def embed_query(self, text: str) -> List[float]:
        return list(self._vec)


class _QACleanupRegistry:
    def __init__(self, storage: PgVectorStorage):
        self.storage = storage
        self.extra_job_ids: Set[str] = set()
        self.extra_user_ids: Set[str] = set()
        self.extra_cv_ids: Set[str] = set()

    def purge(self) -> None:
        with self.storage._get_connection(register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM jobs WHERE id LIKE 'qa_p1_%';")
                    cur.execute("DELETE FROM users WHERE user_id LIKE 'qa_p1_%';")
                    cur.execute(
                        "DELETE FROM user_cvs WHERE cv_id LIKE 'qa_p1_%' OR user_id LIKE 'qa_p1_%';"
                    )
                    if self.extra_job_ids:
                        cur.execute(
                            "DELETE FROM jobs WHERE id = ANY(%s);",
                            (list(self.extra_job_ids),),
                        )
                    if self.extra_user_ids:
                        cur.execute(
                            "DELETE FROM users WHERE user_id = ANY(%s);",
                            (list(self.extra_user_ids),),
                        )
                    if self.extra_cv_ids:
                        cur.execute(
                            "DELETE FROM user_cvs WHERE cv_id = ANY(%s);",
                            (list(self.extra_cv_ids),),
                        )

    def non_qa_job_count(self) -> int:
        with self.storage._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM jobs WHERE id NOT LIKE 'qa_p1_%';")
                return int(cur.fetchone()[0])


@pytest.fixture()
def live_storage():
    storage = PgVectorStorage(**_pg_kwargs())
    registry = _QACleanupRegistry(storage)
    registry.purge()
    baseline_jobs = registry.non_qa_job_count()
    try:
        yield storage, registry
    finally:
        registry.purge()
        assert registry.non_qa_job_count() == baseline_jobs, (
            "Pre-existing non-QA jobs were modified or deleted during QA test!"
        )


# ---------------------------------------------------------------------------
# T2-01: Schema Migration & Idempotency
# ---------------------------------------------------------------------------


def test_t2_01_schema_migration_and_idempotency():
    """Calling PgVectorStorage() twice against live Postgres is idempotent and creates all schema objects."""
    kwargs = _pg_kwargs()
    s1 = PgVectorStorage(**kwargs)
    count_before = s1.count()

    # Second initialization must succeed cleanly with zero data loss
    s2 = PgVectorStorage(**kwargs)
    assert s2.count() == count_before

    with s2._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            # Verify jobs.expired_at column exists as TIMESTAMPTZ
            cur.execute(
                """
                SELECT data_type FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'jobs' AND column_name = 'expired_at';
                """
            )
            expired_at_row = cur.fetchone()
            assert expired_at_row is not None
            assert expired_at_row[0] == "timestamp with time zone"

            # Verify users and user_cvs tables exist with expected columns
            cur.execute(
                """
                SELECT table_name, column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name IN ('users', 'user_cvs');
                """
            )
            cols_by_table: Dict[str, Set[str]] = {"users": set(), "user_cvs": set()}
            for tbl, col in cur.fetchall():
                cols_by_table[tbl].add(col)

            assert {
                "user_id",
                "email",
                "role",
                "first_seen_at",
                "last_seen_at",
                "request_count",
            }.issubset(cols_by_table["users"])

            assert {
                "cv_id",
                "user_id",
                "original_filename",
                "stored_path",
                "content_type",
                "file_size",
                "sha256",
                "inferred_role",
                "inferred_level",
                "skills",
                "uploaded_at",
            }.issubset(cols_by_table["user_cvs"])

            # Verify indexes exist in pg_indexes
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE schemaname = 'public'
                  AND indexname IN (
                      'idx_pg_jobs_expired_at',
                      'idx_users_email',
                      'idx_user_cvs_user_id',
                      'idx_user_cvs_user_sha'
                  );
                """
            )
            found_indexes = {row[0] for row in cur.fetchall()}
            assert found_indexes == {
                "idx_pg_jobs_expired_at",
                "idx_users_email",
                "idx_user_cvs_user_id",
                "idx_user_cvs_user_sha",
            }


# ---------------------------------------------------------------------------
# T2-02: users Upsert & 10-Thread Concurrency
# ---------------------------------------------------------------------------


def test_t2_02_users_upsert_and_10_thread_concurrency(live_storage):
    """Upsert preserves non-empty email and first_seen_at, updates role, and handles 10-thread concurrency."""
    storage, _ = live_storage

    assert storage.upsert_user("qa_p1_usr_1", email="QA.User@Gmail.com", role="CANDIDATE") is True
    first = storage.get_user("qa_p1_usr_1")
    assert first is not None
    assert first["email"] == "qa.user@gmail.com"
    assert first["role"] == "CANDIDATE"
    assert first["request_count"] == 1
    assert first["first_seen_at"] is not None
    assert first["last_seen_at"] is not None

    # Update with empty email + new role -> email preserved, role updated, first_seen_at preserved
    assert storage.upsert_user("qa_p1_usr_1", email="", role="RECRUITER") is True
    second = storage.get_user("qa_p1_usr_1")
    assert second is not None
    assert second["email"] == "qa.user@gmail.com"
    assert second["role"] == "RECRUITER"
    assert second["first_seen_at"] == first["first_seen_at"]
    assert second["last_seen_at"] >= first["last_seen_at"]
    assert second["request_count"] == 2

    # 10 concurrent threads upserting qa_p1_usr_race -> zero errors and exact count == 10
    def _worker(idx: int) -> bool:
        return storage.upsert_user(
            "qa_p1_usr_race",
            email="Race.User@Gmail.com" if idx % 2 == 0 else "",
            role="CANDIDATE",
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_worker, range(10)))

    assert results == [True] * 10
    race_row = storage.get_user("qa_p1_usr_race")
    assert race_row is not None
    assert race_row["request_count"] == 10
    assert race_row["email"] == "race.user@gmail.com"
    assert race_row["role"] == "CANDIDATE"


# ---------------------------------------------------------------------------
# T2-03: Live Expiry Sweep & 30-Day Retention Pruning
# ---------------------------------------------------------------------------


def test_t2_03_live_expiry_sweep_and_30_day_retention_pruning(live_storage):
    """mark_expired_jobs flips past deadlines; prune_expired_jobs(30) deletes ONLY >30d closed rows."""
    storage, _ = live_storage

    jobs_to_seed = [
        (
            _make_job_dict(
                "qa_p1_active",
                is_closed=0,
                expired_date=(QA_REF_NOW + timedelta(days=15)).isoformat(),
            ),
            None,
            "",
        ),
        (
            _make_job_dict(
                "qa_p1_just_expired",
                is_closed=0,
                expired_date=(QA_REF_NOW - timedelta(days=2)).isoformat(),
            ),
            None,
            "",
        ),
        (
            _make_job_dict(
                "qa_p1_recent_closed",
                is_closed=1,
                expired_date=(QA_REF_NOW - timedelta(days=10)).isoformat(),
            ),
            None,
            "",
        ),
        (
            _make_job_dict(
                "qa_p1_old_closed",
                is_closed=1,
                expired_date=(QA_REF_NOW - timedelta(days=45)).isoformat(),
            ),
            None,
            "",
        ),
    ]
    assert storage.save_batch(jobs_to_seed) == 4

    # Set explicit expired_at timestamps for pre-closed rows
    with storage._get_connection(register_vec=False, autocommit=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET expired_at = %s WHERE id = 'qa_p1_recent_closed';",
                    (QA_REF_NOW - timedelta(days=10),),
                )
                cur.execute(
                    "UPDATE jobs SET expired_at = %s WHERE id = 'qa_p1_old_closed';",
                    (QA_REF_NOW - timedelta(days=45),),
                )

    marked = storage.mark_expired_jobs(now=QA_REF_NOW)
    assert marked == 1

    with storage._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, is_closed, expired_at FROM jobs WHERE id LIKE 'qa_p1_%' ORDER BY id;"
            )
            rows_after_mark = {r[0]: (r[1], r[2]) for r in cur.fetchall()}

    assert rows_after_mark["qa_p1_active"][0] == 0
    assert rows_after_mark["qa_p1_active"][1] is None
    assert rows_after_mark["qa_p1_just_expired"][0] == 1
    assert rows_after_mark["qa_p1_just_expired"][1] is not None
    assert rows_after_mark["qa_p1_recent_closed"][0] == 1
    assert rows_after_mark["qa_p1_old_closed"][0] == 1

    pruned = storage.prune_expired_jobs(older_than_days=30, now=QA_REF_NOW)
    assert pruned == 1

    with storage._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM jobs WHERE id LIKE 'qa_p1_%' ORDER BY id;")
            remaining = {r[0] for r in cur.fetchall()}

    assert remaining == {"qa_p1_active", "qa_p1_just_expired", "qa_p1_recent_closed"}
    assert "qa_p1_old_closed" not in remaining


# ---------------------------------------------------------------------------
# T2-04: Live pgvector KNN Status Filter & Fallback Isolation
# ---------------------------------------------------------------------------


def test_t2_04_live_pgvector_knn_status_filter_and_fallback_isolation(live_storage):
    """Live pgvector KNN strictly isolates RECRUITING/EXPIRED in both primary and fallback queries."""
    storage, _ = live_storage

    q_vec = _make_unit_vector(1024, 0)
    near_vec = _make_near_vector(1024)

    seeded = [
        (
            _make_job_dict(
                "qa_p1_knn_rec_1",
                is_closed=0,
                locations="Hà Nội",
                expired_date="2027-01-15",
                title="QA Recruiting HN",
            ),
            q_vec,
            "qa recruiting hn",
        ),
        (
            _make_job_dict(
                "qa_p1_knn_rec_2",
                is_closed=0,
                locations="Đà Nẵng",
                expired_date="2027-01-20",
                title="QA Recruiting DN",
            ),
            near_vec,
            "qa recruiting dn",
        ),
        (
            _make_job_dict(
                "qa_p1_knn_exp_1",
                is_closed=1,
                locations="Hà Nội",
                expired_date="2020-01-15",
                title="QA Expired HN",
            ),
            q_vec,
            "qa expired hn",
        ),
        (
            _make_job_dict(
                "qa_p1_knn_exp_2",
                is_closed=1,
                locations="Đà Nẵng",
                expired_date="2020-01-20",
                title="QA Expired DN",
            ),
            near_vec,
            "qa expired dn",
        ),
    ]
    assert storage.save_batch(seeded) == 4

    # 1. RECRUITING + strict_filters=True
    rec_strict = storage.query_knn_cosine(
        query_vector=q_vec,
        top_k=10,
        locations="Hà Nội",
        platforms="qa_p1_src",
        strict_filters=True,
        status="RECRUITING",
    )
    rec_strict_ids = [r["id"] for r in rec_strict]
    assert "qa_p1_knn_rec_1" in rec_strict_ids
    assert all(r["is_closed"] == 0 for r in rec_strict)
    assert "qa_p1_knn_exp_1" not in rec_strict_ids
    assert "qa_p1_knn_exp_2" not in rec_strict_ids

    # 2. RECRUITING + strict_filters=False + non-matching location "Atlantis" -> forces fallback query
    rec_fallback = storage.query_knn_cosine(
        query_vector=q_vec,
        top_k=10,
        locations="Atlantis",
        strict_filters=False,
        status="RECRUITING",
    )
    rec_fb_ids = [r["id"] for r in rec_fallback]
    assert "qa_p1_knn_rec_1" in rec_fb_ids
    assert "qa_p1_knn_rec_2" in rec_fb_ids
    assert all(r["is_closed"] == 0 for r in rec_fallback)
    assert "qa_p1_knn_exp_1" not in rec_fb_ids
    assert "qa_p1_knn_exp_2" not in rec_fb_ids

    # 3. EXPIRED (strict and fallback via "Atlantis")
    exp_strict = storage.query_knn_cosine(
        query_vector=q_vec,
        top_k=10,
        locations="Hà Nội",
        platforms="qa_p1_src",
        strict_filters=True,
        status="EXPIRED",
    )
    assert [r["id"] for r in exp_strict] == ["qa_p1_knn_exp_1"]
    assert all(r["is_closed"] == 1 for r in exp_strict)

    exp_fallback = storage.query_knn_cosine(
        query_vector=q_vec,
        top_k=10,
        locations="Atlantis",
        strict_filters=False,
        status="EXPIRED",
    )
    exp_fb_ids = [r["id"] for r in exp_fallback]
    assert "qa_p1_knn_exp_1" in exp_fb_ids
    assert "qa_p1_knn_exp_2" in exp_fb_ids
    assert all(r["is_closed"] == 1 for r in exp_fallback)
    assert "qa_p1_knn_rec_1" not in exp_fb_ids
    assert "qa_p1_knn_rec_2" not in exp_fb_ids

    # 4. ALL contains both RECRUITING and EXPIRED
    all_rows = storage.query_knn_cosine(
        query_vector=q_vec,
        top_k=10,
        strict_filters=True,
        status="ALL",
    )
    all_ids = {r["id"] for r in all_rows}
    assert "qa_p1_knn_rec_1" in all_ids
    assert "qa_p1_knn_exp_1" in all_ids
    assert any(r["is_closed"] == 0 for r in all_rows)
    assert any(r["is_closed"] == 1 for r in all_rows)


# ---------------------------------------------------------------------------
# T2-05: Live user_cvs + CVFileStorage Round-Trip
# ---------------------------------------------------------------------------


def test_t2_05_live_user_cvs_and_cv_file_storage_roundtrip(live_storage, tmp_path: Path):
    """CV bytes persisted via CVFileStorage + PgVectorStorage.save_user_cv round-trip with exact SHA-256."""
    storage, registry = live_storage
    cv_store = CVFileStorage(base_dir=tmp_path)

    payload = (
        "Nguyễn Văn QA — Senior Python Backend Engineer\n"
        "Skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes\n"
        "Experience: 5 years building distributed APIs in Ho Chi Minh City.\n"
    ).encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()

    saved_meta = cv_store.save_cv(
        raw_bytes=payload,
        user_id="qa_p1_cv_usr",
        original_filename="CV_Nguyen_Van_QA.txt",
        content_type="text/plain",
    )
    cv_id = saved_meta["cv_id"]
    registry.extra_cv_ids.add(cv_id)

    db_record = {
        **saved_meta,
        "inferred_role": "software",
        "inferred_level": "Senior",
        "skills": ["Python", "FastAPI", "PostgreSQL"],
    }
    returned_id = storage.save_user_cv(db_record)
    assert returned_id == cv_id

    listed = storage.list_user_cvs("qa_p1_cv_usr", limit=10)
    assert len(listed) == 1
    assert listed[0]["cv_id"] == cv_id
    assert listed[0]["sha256"] == expected_sha
    assert listed[0]["file_size"] == len(payload)
    assert listed[0]["original_filename"] == "CV_Nguyen_Van_QA.txt"

    fetched = storage.get_user_cv(cv_id)
    assert fetched is not None
    assert fetched["stored_path"] == saved_meta["stored_path"]
    assert fetched["sha256"] == expected_sha

    read_bytes = cv_store.read_cv(fetched["stored_path"])
    assert read_bytes == payload
    assert hashlib.sha256(read_bytes).hexdigest() == expected_sha


def test_t2_05b_live_handle_crawl_maintenance_and_redis_dedup_sync(
    live_storage, monkeypatch, tmp_path: Path
):
    """End-to-end handle_crawl executes expiry maintenance, persists embedded job to live PG, and syncs live Redis."""
    import services.embedder as embedder_mod
    import services.storage.pgvector_storage as pg_mod
    from crawler.storage.redis_dedup import RedisDeduplicator

    storage, _ = live_storage

    # Seed one past-deadline and one >30d closed QA row relative to QA_REF_NOW
    assert (
        storage.save_batch(
            [
                (
                    _make_job_dict(
                        "qa_p1_crawl_expire_me",
                        is_closed=0,
                        expired_date=(QA_REF_NOW - timedelta(days=3)).isoformat(),
                    ),
                    None,
                    "",
                ),
                (
                    _make_job_dict(
                        "qa_p1_crawl_prune_me",
                        is_closed=1,
                        expired_date=(QA_REF_NOW - timedelta(days=40)).isoformat(),
                    ),
                    None,
                    "",
                ),
            ]
        )
        == 2
    )
    with storage._get_connection(register_vec=False, autocommit=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET expired_at = %s WHERE id = 'qa_p1_crawl_prune_me';",
                    (QA_REF_NOW - timedelta(days=40),),
                )

    class _FastJobEmbedder:
        dim = 1024

        def embed_jobs(self, jobs):
            return [(j, _make_unit_vector(1024, 2), f"{j.title} {j.company_name}") for j in jobs]

    # Anchor live PgVectorStorage maintenance to QA_REF_NOW so pre-existing 2026 jobs stay untouched
    orig_mark = PgVectorStorage.mark_expired_jobs
    orig_prune = PgVectorStorage.prune_expired_jobs
    monkeypatch.setattr(
        pg_mod.PgVectorStorage,
        "mark_expired_jobs",
        lambda self, now=None: orig_mark(self, now=QA_REF_NOW),
    )
    monkeypatch.setattr(
        pg_mod.PgVectorStorage,
        "prune_expired_jobs",
        lambda self, older_than_days=30, now=None: orig_prune(
            self, older_than_days=older_than_days, now=QA_REF_NOW
        ),
    )
    monkeypatch.setattr(embedder_mod, "JobEmbedder", _FastJobEmbedder)

    qa_redis_key = "qa_p1_crawled_job_ids"
    created_dedups: List[RedisDeduplicator] = []

    def _isolated_redis_dedup(**kwargs):
        d = RedisDeduplicator(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            db=int(os.getenv("REDIS_DB", "0")),
            set_key=qa_redis_key,
        )
        created_dedups.append(d)
        return d

    class _LiveOneJobCrawler:
        last_latency_ms = 2.5
        current_page = 1

        def __init__(self, redis_dedup=None, **kwargs):
            self.redis_dedup = redis_dedup

        def crawl(self, on_page_start=None, **kwargs):
            if on_page_start:
                on_page_start(1)
            job = JobPosting(
                id="qa_p1_crawl_new_1",
                source="ybox",
                original_id="qa_new_1",
                url="https://ybox.vn/tuyen-dung/qa-new-1",
                title="QA Crawled Backend Engineer",
                company_name="QA Live Corp",
                job_level="Senior",
                role_category="software",
                expired_date=(QA_REF_NOW + timedelta(days=20)).isoformat(),
            )
            if self.redis_dedup is not None:
                self.redis_dedup.add_id(job.id)
            yield job

        def log_success(self, job, elapsed_ms=0.0):
            pass

    real_sm_cls = rc.StateManager
    monkeypatch.setattr(rc, "RedisDeduplicator", _isolated_redis_dedup)
    monkeypatch.setattr(rc, "YboxCrawler", _LiveOneJobCrawler)
    monkeypatch.setattr(
        rc, "StateManager", lambda: real_sm_cls(state_file=tmp_path / "live_state.json")
    )

    pg_cfg = _pg_kwargs()
    args = _make_crawl_args(
        source="ybox",
        no_embed=False,
        pg_host=pg_cfg["host"],
        pg_port=pg_cfg["port"],
        pg_db=pg_cfg["dbname"],
        pg_user=pg_cfg["user"],
        pg_password=pg_cfg["password"],
        redis_host=os.getenv("REDIS_HOST", "localhost"),
        redis_port=int(os.getenv("REDIS_PORT", "6379")),
        redis_db=int(os.getenv("REDIS_DB", "0")),
        skip_existing=True,
    )

    try:
        rc.handle_crawl(args, stop_event=threading.Event())

        # Verify maintenance ran, new job persisted with non-null embedding, and live Redis synced
        with storage._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, is_closed, embedding IS NOT NULL FROM jobs WHERE id LIKE 'qa_p1_crawl_%';"
                )
                rows = {r[0]: (r[1], r[2]) for r in cur.fetchall()}

        assert "qa_p1_crawl_prune_me" not in rows
        assert rows["qa_p1_crawl_expire_me"][0] == 1
        assert rows["qa_p1_crawl_new_1"] == (0, True)

        assert created_dedups and created_dedups[0].is_connected
        assert created_dedups[0].is_seen("qa_p1_crawl_new_1") is True
    finally:
        for d in created_dedups:
            d.clear()


# ---------------------------------------------------------------------------
# T4-01: Header Injection, Null Bytes, UTF-8/Emojis, 10 KB Fuzzing + [DEFECT-QA-01]
# ---------------------------------------------------------------------------


def test_t4_01_header_injection_10kb_fuzzing_and_defect_qa_01_regression(
    live_storage, monkeypatch, tmp_path: Path
):
    """FastAPI TestClient + live Postgres safely handles SQLi, null bytes, UTF-8/emojis, and 10 KB headers."""
    storage, registry = live_storage

    monkeypatch.setattr(api_mod, "storage", storage)
    monkeypatch.setattr(api_mod, "embedder", _FastFakeEmbedder())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    monkeypatch.setattr(api_mod, "role_classifier", None)

    client = TestClient(api_mod.app)

    # 1. SQL injection payload in gateway headers
    sqli_uid = "'; DROP TABLE users; --"
    registry.extra_user_ids.add(sqli_uid)
    r_sqli = client.get(
        "/api/jobs/search",
        params={"q": "Python", "top_k": 3},
        headers={
            "X-User-Id": sqli_uid,
            "X-User-Email": "qa_p1_sqli@example.com' OR '1'='1",
            "X-User-Role": "ADMIN'; DROP TABLE jobs; --",
        },
    )
    assert r_sqli.status_code == 200
    assert r_sqli.json()["user_id"] == sqli_uid
    sqli_row = storage.get_user(sqli_uid)
    assert sqli_row is not None
    assert sqli_row["request_count"] == 1

    # 2. Null bytes in gateway headers (stripped cleanly)
    r_null = client.get(
        "/api/jobs/search",
        params={"q": "Python", "top_k": 3},
        headers={
            "X-User-Id": "qa_p1_null\x00user",
            "X-User-Email": "qa_p1_null\x00@gmail.com",
            "X-User-Role": "CAND\x00IDATE",
        },
    )
    assert r_null.status_code == 200
    assert r_null.json()["user_id"] == "qa_p1_nulluser"
    null_row = storage.get_user("qa_p1_nulluser")
    assert null_row is not None
    assert "\x00" not in null_row["user_id"]
    assert "\x00" not in null_row["email"]
    assert "\x00" not in null_row["role"]

    # 3. Vietnamese UTF-8 + emojis via ASGI Request header + live upsert + JSON POST search
    utf8_uid = "qa_p1_Nguyễn_Văn_🔥"
    utf8_email = "qa_p1_TiếngViệt_🚀@Gmail.com"
    utf8_role = "ỨngViên_🔥"
    assert storage.upsert_user(utf8_uid, email=utf8_email, role=utf8_role) is True
    utf8_row = storage.get_user(utf8_uid)
    assert utf8_row is not None
    assert utf8_row["user_id"] == utf8_uid
    assert utf8_row["email"] == utf8_email.lower()
    assert utf8_row["role"] == utf8_role

    r_utf8_post = client.post(
        "/api/jobs/search",
        json={"user_id": utf8_uid, "keyword": "Lập trình viên Python 🔥", "top_k": 3},
    )
    assert r_utf8_post.status_code == 200
    assert r_utf8_post.json()["user_id"] == utf8_uid

    # Raw UTF-8 bytes delivered on an ASGI HTTP request header (latin-1 decoded by Starlette)
    asgi_req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/jobs/search",
            "headers": [
                (b"x-user-id", "qa_p1_hdr_Nguyễn_🔥".encode("utf-8")),
                (b"x-user-email", "qa_p1_hdr@gmail.com".encode("utf-8")),
            ],
        }
    )
    resolved_asgi_uid = api_mod._resolve_and_track_gateway_user(asgi_req)
    registry.extra_user_ids.add(resolved_asgi_uid)
    assert len(resolved_asgi_uid) <= 128
    assert storage.get_user(resolved_asgi_uid) is not None

    # 4. 10,000-char X-User-Id ([DEFECT-QA-01] regression: response user_id clamped to <=128 matching DB row)
    huge_uid = "qa_p1_" + ("x" * 10_000)
    expected_clamped = huge_uid[:128]
    r_huge = client.get(
        "/api/jobs/search",
        params={"q": "Backend", "top_k": 3},
        headers={
            "X-User-Id": huge_uid,
            "X-User-Email": "qa_p1_" + ("e" * 10_000) + "@gmail.com",
            "X-User-Role": "R" * 10_000,
        },
    )
    assert r_huge.status_code == 200
    resp_uid = r_huge.json()["user_id"]
    assert len(resp_uid) == 128
    assert resp_uid == expected_clamped

    huge_row = storage.get_user(resp_uid)
    assert huge_row is not None
    assert huge_row["user_id"] == resp_uid
    assert len(huge_row["email"]) == 320
    assert len(huge_row["role"]) == 64
    assert huge_row["request_count"] == 1

    # Verify users table is still completely intact
    with storage._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.users');")
            assert cur.fetchone()[0] == "users"


# ---------------------------------------------------------------------------
# T4-02: Malformed Date Fuzzing in Live Expiry Sweep
# ---------------------------------------------------------------------------


def test_t4_02_malformed_date_fuzzing_in_live_sweep(live_storage):
    """Garbage expired_date strings do not crash mark_expired_jobs() or close active rows."""
    storage, _ = live_storage

    garbage_cases = [
        ("qa_p1_bad_date_1", "N/A"),
        ("qa_p1_bad_date_2", "99/99/9999"),
        ("qa_p1_bad_date_3", "🔥"),
        ("qa_p1_bad_date_4", "x" * 5000),
    ]
    records = [
        (_make_job_dict(jid, is_closed=0, expired_date=bad_dt), None, "")
        for jid, bad_dt in garbage_cases
    ]
    assert storage.save_batch(records) == 4

    marked = storage.mark_expired_jobs(now=QA_REF_NOW)
    assert marked == 0

    with storage._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, is_closed, expired_at FROM jobs WHERE id LIKE 'qa_p1_bad_date_%' ORDER BY id;"
            )
            rows = cur.fetchall()

    assert len(rows) == 4
    for jid, is_closed, expired_at in rows:
        assert is_closed == 0, f"{jid} was unexpectedly closed"
        assert expired_at is None, f"{jid} unexpectedly got expired_at={expired_at}"


# ---------------------------------------------------------------------------
# T4-03: Outage Resilience + [DEFECT-QA-02] & [DEFECT-QA-03] Regressions
# ---------------------------------------------------------------------------


def _make_crawl_args(**overrides) -> SimpleNamespace:
    defaults = {
        "verbose": False,
        "sqlite": None,
        "no_embed": True,
        "pg_host": "127.0.0.1",
        "pg_port": 5432,
        "pg_db": "crawljd",
        "pg_user": "crawljd",
        "pg_password": "crawljd_secret",
        "redis_host": "127.0.0.1",
        "redis_port": 6379,
        "redis_db": 0,
        "source": "all",
        "role": None,
        "limit": None,
        "max_pages": 1,
        "max_safety_pages": 5,
        "max_age_days": 30,
        "close_within_days": None,
        "expired_retention_days": 30,
        "kafka": False,
        "kafka_bootstrap": "localhost:9092",
        "delay_min": 0.0,
        "delay_max": 0.0,
        "skip_existing": False,
        "resume": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_t4_03a_defect_qa_02_pg_outage_raises_runtime_error_not_system_exit(monkeypatch):
    """[DEFECT-QA-02] Under scheduler stop_event, PG outage raises RuntimeError (not SystemExit)."""
    import services.storage.pgvector_storage as pg_mod

    def _boom(*args, **kwargs):
        raise psycopg.OperationalError("simulated Postgres connection refused")

    monkeypatch.setattr(pg_mod, "PgVectorStorage", _boom)

    args = _make_crawl_args(source="ybox")

    # Direct handle_crawl with stop_event must raise RuntimeError (not SystemExit)
    with pytest.raises(RuntimeError, match="Failed to connect to PostgreSQL"):
        rc.handle_crawl(args, stop_event=threading.Event())

    # Scheduler run_once() traps RuntimeError cleanly and returns False without killing the process
    scheduler = DailyCrawlerScheduler(crawl_fn=lambda: None, run_time="08:00")
    scheduler.crawl_fn = lambda: rc.handle_crawl(args, stop_event=scheduler.stop_event)
    assert scheduler.run_once() is False


def test_t4_03b_defect_qa_03_flush_failure_checkpoints_failed_and_continues_platform_2(
    monkeypatch, tmp_path: Path
):
    """[DEFECT-QA-03] Flush failure in platform 1 checkpoints 'failed' and platform 2 still runs cleanly."""
    import services.storage.pgvector_storage as pg_mod

    saved_jobs: List[str] = []

    class _FlakyPgStorage:
        def __init__(self, **kwargs):
            pass

        def count(self) -> int:
            return len(saved_jobs)

        def count_by_source(self) -> Dict[str, int]:
            return {"itviec": len(saved_jobs)}

        def count_by_role(self) -> Dict[str, int]:
            return {}

        def count_by_level(self) -> Dict[str, int]:
            return {}

        def count_embedded(self) -> int:
            return 0

        def get_existing_ids(self, source=None):
            return set()

        def mark_expired_jobs(self) -> int:
            return 0

        def prune_expired_jobs(self, older_than_days: int = 30) -> int:
            return 0

        def save_jobs(self, jobs, embed=False, embedder=None) -> int:
            if any(j.source == "vietnamworks" for j in jobs):
                raise RuntimeError("simulated DB flush failure on platform 1")
            for j in jobs:
                saved_jobs.append(j.id)
            return len(jobs)

    class _YieldOneCrawler:
        source_name = ""
        last_latency_ms = 1.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            yield JobPosting(
                id=f"qa_p1_{self.source_name}_1",
                source=self.source_name,
                original_id="1",
                url=f"https://example.com/{self.source_name}/1",
                title=f"Engineer at {self.source_name}",
                company_name="QA Corp",
            )

        def log_success(self, job, elapsed_ms=0.0):
            pass

    class _Platform1Crawler(_YieldOneCrawler):
        source_name = "vietnamworks"

    class _Platform2Crawler(_YieldOneCrawler):
        source_name = "itviec"

    class _EmptyCrawler:
        last_latency_ms = 0.0
        current_page = 1

        def __init__(self, **kwargs):
            pass

        def crawl(self, **kwargs):
            return iter(())

        def log_success(self, job, elapsed_ms=0.0):
            pass

    class _OfflineDedup:
        is_connected = False

        def __init__(self, **kwargs):
            pass

    state_file = tmp_path / "crawler_state.json"
    real_sm_cls = rc.StateManager
    monkeypatch.setattr(pg_mod, "PgVectorStorage", _FlakyPgStorage)
    monkeypatch.setattr(rc, "RedisDeduplicator", _OfflineDedup)
    monkeypatch.setattr(rc, "StateManager", lambda: real_sm_cls(state_file=state_file))

    monkeypatch.setattr(rc, "VietnamWorksCrawler", _Platform1Crawler)
    monkeypatch.setattr(rc, "ITviecCrawler", _Platform2Crawler)
    for attr in (
        "CareerLinkCrawler",
        "TimViec365Crawler",
        "IndeedCrawler",
        "TopCVCrawler",
        "TopDevCrawler",
        "GlintsCrawler",
        "CareerVietCrawler",
        "JobsGOCrawler",
        "Vieclam24hCrawler",
        "OneTwoThreeJobCrawler",
        "YboxCrawler",
    ):
        monkeypatch.setattr(rc, attr, _EmptyCrawler)

    args = _make_crawl_args(source="all")
    rc.handle_crawl(args, stop_event=threading.Event())

    # Platform 1 failed during flush -> checkpointed as 'failed'
    sm_after = real_sm_cls(state_file=state_file)
    assert sm_after.state["vietnamworks"]["status"] == "failed"

    # Platform 2 STILL executed and persisted cleanly
    assert saved_jobs == ["qa_p1_itviec_1"]
    assert sm_after.state["itviec"]["status"] == "completed"


def test_t4_03c_cv_download_strips_crlf_and_tracks_gateway_headers_and_api_outage_503(
    live_storage, monkeypatch, tmp_path: Path
):
    """GET /api/jobs/cvs/{cv_id} strips CRLF from content_type, tracks gateway headers, and API fails safely on DB outage."""
    storage, registry = live_storage
    cv_store = CVFileStorage(base_dir=tmp_path)

    monkeypatch.setattr(api_mod, "storage", storage)
    monkeypatch.setattr(api_mod, "embedder", _FastFakeEmbedder())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)

    cv_bytes = b"QA Candidate Resume\nPython FastAPI PostgreSQL\n"
    saved = cv_store.save_cv(
        raw_bytes=cv_bytes,
        user_id="qa_p1_dl_owner",
        original_filename="qa_resume.txt",
        content_type="text/plain",
    )
    cv_id = saved["cv_id"]
    registry.extra_cv_ids.add(cv_id)
    storage.save_user_cv(saved)

    # Inject CRLF + XSS payload directly into DB content_type column
    with storage._get_connection(register_vec=False, autocommit=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE user_cvs SET content_type = %s WHERE cv_id = %s;",
                    ("text/html\r\nX-Injected: evil", cv_id),
                )

    client = TestClient(api_mod.app)

    # Non-owner gateway viewer is blocked by IDOR guard (404), while identity is still tracked
    resp_idor = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={
            "X-User-Id": "qa_p1_dl_viewer",
            "X-User-Email": "QA.Viewer@Gmail.com",
            "X-User-Role": "RECRUITER",
        },
    )
    assert resp_idor.status_code == 404

    # Gateway headers on download were tracked into live users table
    viewer = storage.get_user("qa_p1_dl_viewer")
    assert viewer is not None
    assert viewer["email"] == "qa.viewer@gmail.com"
    assert viewer["role"] == "RECRUITER"
    assert viewer["request_count"] == 1

    # Owner download succeeds with safe extension-derived Content-Type + nosniff (ignoring tampered DB content_type)
    resp = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={
            "X-User-Id": "qa_p1_dl_owner",
            "X-User-Email": "QA.Owner@Gmail.com",
            "X-User-Role": "CANDIDATE",
        },
    )
    assert resp.status_code == 200
    assert resp.content == cv_bytes
    assert "x-injected" not in {k.lower() for k in resp.headers.keys()}
    assert "\r" not in resp.headers.get("content-type", "")
    assert "\n" not in resp.headers.get("content-type", "")
    assert resp.headers.get("content-type") == "text/plain; charset=utf-8"
    assert resp.headers.get("x-content-type-options") == "nosniff"

    # ADMIN role can also inspect the CV
    resp_admin = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={"X-User-Id": "qa_p1_dl_admin", "X-User-Role": "ADMIN"},
    )
    assert resp_admin.status_code == 200
    assert resp_admin.content == cv_bytes

    # Headerless direct call remains open
    resp_direct = client.get(f"/api/jobs/cvs/{cv_id}")
    assert resp_direct.status_code == 200
    assert resp_direct.content == cv_bytes
    assert resp_direct.headers.get("x-content-type-options") == "nosniff"

    # API outage resilience: upsert_user failure fails open (HTTP 200), KNN failure returns HTTP 503
    monkeypatch.setattr(
        storage,
        "upsert_user",
        lambda *a, **kw: (_ for _ in ()).throw(psycopg.OperationalError("users write failed")),
    )
    r_fail_open = client.get(
        "/api/jobs/search",
        params={"q": "Python", "top_k": 2},
        headers={"X-User-Id": "qa_p1_outage_usr", "X-User-Email": "qa_p1@gmail.com"},
    )
    assert r_fail_open.status_code == 200
    assert r_fail_open.json()["user_id"] == "qa_p1_outage_usr"

    monkeypatch.setattr(
        storage,
        "query_knn_cosine",
        lambda *a, **kw: (_ for _ in ()).throw(psycopg.OperationalError("db down")),
    )
    r_outage = client.get("/api/jobs/search", params={"q": "Python", "top_k": 2})
    assert r_outage.status_code == 503
    assert r_outage.json() == {"detail": "Database temporarily unavailable"}


def test_stage6_live_job_renewal_and_cv_dedup_quota(live_storage, monkeypatch, tmp_path: Path):
    """Live Postgres: renewed job clears expired_at & stays active; CV SHA-256 dedup & per-user quota work end-to-end."""
    storage, registry = live_storage

    # 1. Seed an expired job with expired_at 45 days before QA_REF_NOW
    old_job = _make_job_dict(
        "qa_p1_renew_job",
        is_closed=1,
        expired_date=(QA_REF_NOW - timedelta(days=45)).isoformat(),
    )
    assert storage.save_batch([(old_job, None, "")]) == 1
    with storage._get_connection(register_vec=False, autocommit=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET expired_at = %s WHERE id = 'qa_p1_renew_job';",
                    (QA_REF_NOW - timedelta(days=45),),
                )

    # 2. Renew job with is_closed=0 and future relative expired_date ("Còn 15 ngày")
    renewed_job = _make_job_dict(
        "qa_p1_renew_job",
        is_closed=0,
        expired_date="Còn 15 ngày",
    )
    renewed_job["crawled_at"] = (QA_REF_NOW + timedelta(hours=1)).isoformat()
    assert storage.save_batch([(renewed_job, None, "")]) == 1

    # 3. Run live mark_expired_jobs + prune_expired_jobs -> renewed job must stay active and unpruned
    assert storage.mark_expired_jobs(now=QA_REF_NOW) == 0
    assert storage.prune_expired_jobs(older_than_days=30, now=QA_REF_NOW) == 0

    with storage._get_connection(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT is_closed, expired_date, expired_at FROM jobs WHERE id = 'qa_p1_renew_job';"
            )
            row = cur.fetchone()
    assert row is not None
    assert row[0] == 0
    assert row[1] == "Còn 15 ngày"
    assert row[2] is None

    # 4. Live Postgres + FastAPI CV SHA-256 deduplication & per-user quota
    cv_store = CVFileStorage(base_dir=tmp_path, max_per_user=1, max_total_bytes=1024 * 1024)
    monkeypatch.setattr(api_mod, "storage", storage)
    monkeypatch.setattr(api_mod, "embedder", _FastFakeEmbedder())
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)

    client = TestClient(api_mod.app)
    headers = {"X-User-Id": "qa_p1_dedup_usr", "X-User-Role": "CANDIDATE"}
    cv_bytes_1 = b"Senior Python Engineer - 5 years FastAPI, PostgreSQL, Docker"

    r1 = client.post("/api/jobs/cv-search", files={"file": ("cv1.txt", cv_bytes_1, "text/plain")}, headers=headers)
    assert r1.status_code == 200
    cv_id_1 = r1.json()["cv_id"]
    assert cv_id_1 is not None
    registry.extra_cv_ids.add(cv_id_1)

    # Duplicate upload -> same cv_id, still 1 DB row and 1 file on disk
    r2 = client.post("/api/jobs/cv-search", files={"file": ("cv1_dup.txt", cv_bytes_1, "text/plain")}, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["cv_id"] == cv_id_1
    assert storage.count_user_cvs("qa_p1_dedup_usr") == 1
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 1

    # Distinct CV exceeding max_per_user=1 -> fails open (200, cv_id=None, count still 1)
    cv_bytes_2 = b"Principal Rust Systems Engineer - 8 years Tokio, PostgreSQL, Linux"
    r3 = client.post("/api/jobs/cv-search", files={"file": ("cv2.txt", cv_bytes_2, "text/plain")}, headers=headers)
    assert r3.status_code == 200
    assert r3.json()["cv_id"] is None
    assert storage.count_user_cvs("qa_p1_dedup_usr") == 1
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 1


def test_live_enum_location_aliases_and_filter_options(live_storage):
    """Verify write-time location normalization, exact LIKE filtering, and canonical filter options on live Postgres."""
    storage, _ = live_storage
    vec = _make_unit_vector(axis=17)
    hcm_ascii = _make_job_dict(
        "qa_p1_enum_hcm_ascii",
        source="vietnamworks",
        title="Backend Python Engineer HCM",
        locations="Ho Chi Minh",
        is_closed=0,
    )
    hcm_ascii["job_level"] = "Middle"
    hcm_synonym = _make_job_dict(
        "qa_p1_enum_hcm_synonym",
        source="vietnamworks",
        title="Backend Python Engineer HCMC",
        locations="HCMC",
        is_closed=0,
    )
    hcm_synonym["job_level"] = "Middle"
    hn_ascii = _make_job_dict(
        "qa_p1_enum_hn_ascii",
        source="vietnamworks",
        title="Backend Python Engineer HN",
        locations="Ha Noi",
        is_closed=0,
    )
    hn_ascii["job_level"] = "Senior"
    dn_junior = _make_job_dict(
        "qa_p1_enum_dn_junior",
        source="vietnamworks",
        title="Backend Python Engineer DN",
        locations="Da Nang",
        is_closed=0,
    )
    dn_junior["job_level"] = "Junior"
    storage.save_batch(
        [
            (hcm_ascii, vec, "hcm"),
            (hcm_synonym, vec, "hcmc"),
            (hn_ascii, vec, "hn"),
            (dn_junior, vec, "dn"),
        ]
    )

    # save_batch normalizes 'Ho Chi Minh' -> 'Hồ Chí Minh'; exact LIKE matches normalized HCM ONLY (excludes 'HCMC', 'Hà Nội', 'Đà Nẵng')
    hcm_matches = storage.query_knn_cosine(
        query_vector=vec,
        top_k=50,
        locations=["Hồ Chí Minh"],
        platforms=["vietnamworks"],
        level="Middle",
        status="RECRUITING",
    )
    hcm_ids = {r["id"] for r in hcm_matches}
    assert "qa_p1_enum_hcm_ascii" in hcm_ids
    assert "qa_p1_enum_hcm_synonym" not in hcm_ids
    assert "qa_p1_enum_hn_ascii" not in hcm_ids
    assert "qa_p1_enum_dn_junior" not in hcm_ids

    # Exact LIKE: unaccented 'Ho Chi Minh' does NOT match normalized 'Hồ Chí Minh' or synonym 'HCMC'
    hcm_raw_matches = storage.query_knn_cosine(
        query_vector=vec,
        top_k=50,
        locations=["Ho Chi Minh"],
        platforms=["vietnamworks"],
        level="Middle",
        status="RECRUITING",
    )
    hcm_raw_ids = {r["id"] for r in hcm_raw_matches}
    assert "qa_p1_enum_hcm_ascii" not in hcm_raw_ids
    assert "qa_p1_enum_hcm_synonym" not in hcm_raw_ids

    # Multi-choice levels (Middle + Senior) + multi-choice canonical locations (Hồ Chí Minh + Hà Nội) strictly returns BOTH and excludes Junior/Đà Nẵng & HCMC
    multi_matches = storage.query_knn_cosine(
        query_vector=vec,
        top_k=50,
        locations=["Hồ Chí Minh", "Hà Nội"],
        platforms=["vietnamworks"],
        level=["Middle", "Senior"],
        status="RECRUITING",
    )
    multi_ids = {r["id"] for r in multi_matches}
    assert "qa_p1_enum_hcm_ascii" in multi_ids
    assert "qa_p1_enum_hn_ascii" in multi_ids
    assert "qa_p1_enum_hcm_synonym" not in multi_ids
    assert "qa_p1_enum_dn_junior" not in multi_ids

    # Live DB filter options endpoint helper returns 9 canonical locations with zero ASCII duplicates
    opts = storage.get_filter_options(status="RECRUITING")
    assert opts["status_filter"] == "RECRUITING"
    assert opts["statuses"]["RECRUITING"] >= 4
    loc_map = {item["value"]: item["count"] for item in opts["locations"]}
    assert len(loc_map) == 9
    assert "Ho Chi Minh" not in loc_map
    assert "Ha Noi" not in loc_map
    assert "Da Nang" not in loc_map
    assert loc_map["Hồ Chí Minh"] >= 1
    assert loc_map["Hà Nội"] >= 1
    assert loc_map["Đà Nẵng"] >= 1


# ---------------------------------------------------------------------------
# Filter-Fix Live PostgreSQL Integration Tests (F-T2-01, F-T2-02, F-T2-03)
# ---------------------------------------------------------------------------


def test_f_t2_01_live_location_backfill_and_exact_like(live_storage):
    """F-T2-01: Startup backfill normalizes raw ASCII locations idempotently and exact LIKE matches canonical form."""
    storage, _ = live_storage
    job_id = "qa_p1_f_t2_01_raw_hcm"
    vec = _make_unit_vector(axis=19)

    try:
        # Insert raw ASCII location directly via SQL (bypassing save_batch normalization)
        with storage._get_connection(register_vec=True, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO jobs (
                            id, source, original_id, url, title, company_name,
                            locations, job_level, is_closed, crawled_at, embedding
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s::vector
                        );
                        """,
                        (
                            job_id,
                            "vietnamworks",
                            job_id,
                            f"https://qa.occupify.local/jobs/{job_id}",
                            "QA Backfill Engineer",
                            "QA Test Corp",
                            "Ho Chi Minh, District 1",
                            "Senior",
                            0,
                            QA_REF_NOW.isoformat(),
                            vec,
                        ),
                    )
                    cur.execute("SELECT locations FROM jobs WHERE id = %s;", (job_id,))
                    assert cur.fetchone()[0] == "Ho Chi Minh, District 1"

        # 1st PgVectorStorage() init runs startup backfill
        s1 = PgVectorStorage(**_pg_kwargs())
        with s1._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT locations FROM jobs WHERE id = %s;", (job_id,))
                normalized_val = cur.fetchone()[0]
        assert normalized_val == "Hồ Chí Minh, District 1"

        # Exact LIKE query with canonical 'Hồ Chí Minh' matches normalized row
        matched = s1.query_knn_cosine(
            query_vector=vec,
            top_k=50,
            locations=["Hồ Chí Minh"],
            platforms=["vietnamworks"],
            status="RECRUITING",
        )
        assert job_id in {r["id"] for r in matched}

        # Exact LIKE query with unaccented 'Ho Chi Minh' does NOT match
        raw_matched = s1.query_knn_cosine(
            query_vector=vec,
            top_k=50,
            locations=["Ho Chi Minh"],
            platforms=["vietnamworks"],
            status="RECRUITING",
        )
        assert job_id not in {r["id"] for r in raw_matched}

        # 2nd PgVectorStorage() init is idempotent (0 errors, identical normalized text)
        s2 = PgVectorStorage(**_pg_kwargs())
        with s2._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT locations FROM jobs WHERE id = %s;", (job_id,))
                after_second_init = cur.fetchone()[0]
        assert after_second_init == "Hồ Chí Minh, District 1"
    finally:
        with storage._get_connection(register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM jobs WHERE id = %s;", (job_id,))


def test_f_t2_02_live_strict_level_default_and_explicit_backfill(live_storage):
    """F-T2-02: Default strict_filters=True returns strictly Entry jobs (0 Senior); explicit strict_filters=False backfills Senior."""
    storage, _ = live_storage
    vec = _make_unit_vector(axis=20)
    src = "qa_p1_f_t2_02_src"
    seeded_ids = [
        "qa_p1_f_t2_02_entry_1",
        "qa_p1_f_t2_02_senior_1",
        "qa_p1_f_t2_02_senior_2",
        "qa_p1_f_t2_02_senior_3",
    ]

    try:
        entry_job = _make_job_dict(
            seeded_ids[0],
            source=src,
            title="QA Entry Python Developer",
            locations="Hồ Chí Minh",
            is_closed=0,
        )
        entry_job["job_level"] = "Entry"

        senior_jobs = []
        for idx, jid in enumerate(seeded_ids[1:], start=1):
            sj = _make_job_dict(
                jid,
                source=src,
                title=f"QA Senior Python Architect {idx}",
                locations="Hồ Chí Minh",
                is_closed=0,
            )
            sj["job_level"] = "Senior"
            senior_jobs.append(sj)

        records = [(entry_job, vec, "entry")] + [(sj, vec, "senior") for sj in senior_jobs]
        assert storage.save_batch(records) == 4

        # 1. Scoped to seeded source WITHOUT passing strict_filters -> strictly 1 Entry result and 0 Senior results
        scoped_default = storage.query_knn_cosine(
            query_vector=vec,
            level=["Entry"],
            platforms=[src],
            top_k=10,
        )
        assert len(scoped_default) == 1
        assert scoped_default[0]["id"] == seeded_ids[0]
        assert scoped_default[0]["job_level"] == "Entry"
        assert all(r["job_level"] != "Senior" for r in scoped_default)

        # 2. Unscoped query WITHOUT passing strict_filters -> 100% Entry, 0 Senior, none of seeded Senior jobs leaked
        unscoped_default = storage.query_knn_cosine(
            query_vector=vec,
            level=["Entry"],
            top_k=10,
        )
        unscoped_ids = {r["id"] for r in unscoped_default}
        assert seeded_ids[0] in unscoped_ids
        assert all("Entry" in (r.get("job_level") or "") for r in unscoped_default)
        assert not any(jid in unscoped_ids for jid in seeded_ids[1:])

        # 3. Explicit strict_filters=False backfills the 3 Senior jobs alongside the 1 Entry job
        relaxed = storage.query_knn_cosine(
            query_vector=vec,
            level=["Entry"],
            platforms=[src],
            top_k=10,
            strict_filters=False,
        )
        relaxed_ids = {r["id"] for r in relaxed}
        assert seeded_ids[0] in relaxed_ids
        for senior_id in seeded_ids[1:]:
            assert senior_id in relaxed_ids
        assert any(r["job_level"] == "Senior" for r in relaxed)
    finally:
        with storage._get_connection(register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM jobs WHERE id = ANY(%s);", (seeded_ids,))


def test_f_t2_03_live_multi_platform_and_all(live_storage):
    """F-T2-03: platforms=['all'] & ['all','itviec'] return all 3 platforms; ['vietnamworks','itviec'] excludes topcv."""
    storage, _ = live_storage
    vec = _make_unit_vector(axis=21)
    seeded_ids = [
        "qa_p1_f_t2_03_vnw",
        "qa_p1_f_t2_03_itv",
        "qa_p1_f_t2_03_tcv",
    ]

    try:
        records = [
            (
                _make_job_dict(
                    seeded_ids[0],
                    source="vietnamworks",
                    title="QA Platform VNW Engineer",
                    locations="Cần Thơ",
                    is_closed=0,
                ),
                vec,
                "vnw",
            ),
            (
                _make_job_dict(
                    seeded_ids[1],
                    source="itviec",
                    title="QA Platform ITviec Engineer",
                    locations="Cần Thơ",
                    is_closed=0,
                ),
                vec,
                "itv",
            ),
            (
                _make_job_dict(
                    seeded_ids[2],
                    source="topcv",
                    title="QA Platform TopCV Engineer",
                    locations="Cần Thơ",
                    is_closed=0,
                ),
                vec,
                "tcv",
            ),
        ]
        assert storage.save_batch(records) == 3

        # 1. platforms=["all"] returns all 3 platforms
        all_res = storage.query_knn_cosine(
            query_vector=vec,
            top_k=10,
            locations=["Cần Thơ"],
            platforms=["all"],
            status="RECRUITING",
        )
        all_ids = {r["id"] for r in all_res}
        assert set(seeded_ids).issubset(all_ids)
        assert {"vietnamworks", "itviec", "topcv"}.issubset({r["source"] for r in all_res})

        # 2. platforms=["all", "itviec"] returns all 3 platforms
        all_plus_res = storage.query_knn_cosine(
            query_vector=vec,
            top_k=10,
            locations=["Cần Thơ"],
            platforms=["all", "itviec"],
            status="RECRUITING",
        )
        all_plus_ids = {r["id"] for r in all_plus_res}
        assert set(seeded_ids).issubset(all_plus_ids)
        assert {"vietnamworks", "itviec", "topcv"}.issubset({r["source"] for r in all_plus_res})

        # 3. platforms=["vietnamworks", "itviec"] returns ONLY those 2 and excludes topcv
        multi_res = storage.query_knn_cosine(
            query_vector=vec,
            top_k=10,
            locations=["Cần Thơ"],
            platforms=["vietnamworks", "itviec"],
            status="RECRUITING",
        )
        multi_ids = {r["id"] for r in multi_res}
        assert seeded_ids[0] in multi_ids
        assert seeded_ids[1] in multi_ids
        assert seeded_ids[2] not in multi_ids
        assert {r["source"] for r in multi_res}.issubset({"vietnamworks", "itviec"})
    finally:
        with storage._get_connection(register_vec=False, autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM jobs WHERE id = ANY(%s);", (seeded_ids,))
