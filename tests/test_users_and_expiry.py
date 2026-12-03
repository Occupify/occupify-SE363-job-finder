"""Unit tests for freshness defaults, PgVectorStorage users/expiry/status, and CVFileStorage.

Covers TEST_PLAN.md items T1-01, T1-05, T1-07, and T4-01/T4-02 unit invariants.
"""

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest

from crawler.models.freshness import JobFreshnessFilter, parse_date_string
from crawler.models.job import JobPosting
from services.storage import (
    CANONICAL_LOCATIONS,
    CONFIGURED_PLATFORMS,
    CVFileStorage,
    CVQuotaExceededError,
    PgVectorStorage,
)
from services.storage.pgvector_storage import (
    VALID_JOB_STATUSES,
    _coerce_vector,
    normalize_job_status,
)


# ---------------------------------------------------------------------------
# Helpers for isolated PgVectorStorage unit testing (no live DB required)
# ---------------------------------------------------------------------------

class _FakeTransaction:
    def __init__(self, events: List[str]):
        self.events = events

    def __enter__(self):
        self.events.append("tx_enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.events.append("tx_exit_err" if exc_type else "tx_exit_ok")
        return False


class _FakeCursor:
    def __init__(
        self,
        executed: List[Tuple[str, Any]],
        fetchall_queue: Optional[List[List[Tuple[Any, ...]]]] = None,
        fetchone_queue: Optional[List[Optional[Tuple[Any, ...]]]] = None,
        descriptions_queue: Optional[List[List[Tuple[str]]]] = None,
        rowcount_value: int = 0,
    ):
        self.executed = executed
        self._fetchall_queue = fetchall_queue if fetchall_queue is not None else []
        self._fetchone_queue = fetchone_queue if fetchone_queue is not None else []
        self._descriptions_queue = descriptions_queue if descriptions_queue is not None else []
        self.description: List[Tuple[str]] = []
        self.rowcount = rowcount_value

    def execute(self, sql: str, params: Any = None):
        self.executed.append((sql, params))
        if self._descriptions_queue:
            self.description = self._descriptions_queue.pop(0)

    def executemany(self, sql: str, seq: Any):
        self.executed.append((sql, list(seq)))
        self.rowcount = len(seq)

    def fetchall(self):
        if self._fetchall_queue:
            return self._fetchall_queue.pop(0)
        return []

    def fetchone(self):
        if self._fetchone_queue:
            return self._fetchone_queue.pop(0)
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(
        self,
        executed: List[Tuple[str, Any]],
        tx_events: Optional[List[str]] = None,
        fetchall_queue: Optional[List[List[Tuple[Any, ...]]]] = None,
        fetchone_queue: Optional[List[Optional[Tuple[Any, ...]]]] = None,
        descriptions_queue: Optional[List[List[Tuple[str]]]] = None,
        rowcount_value: int = 0,
    ):
        self.executed = executed
        self.tx_events = tx_events if tx_events is not None else []
        self._fetchall_queue = fetchall_queue if fetchall_queue is not None else []
        self._fetchone_queue = fetchone_queue if fetchone_queue is not None else []
        self._descriptions_queue = descriptions_queue if descriptions_queue is not None else []
        self._rowcount_value = rowcount_value

    def cursor(self):
        return _FakeCursor(
            executed=self.executed,
            fetchall_queue=self._fetchall_queue,
            fetchone_queue=self._fetchone_queue,
            descriptions_queue=self._descriptions_queue,
            rowcount_value=self._rowcount_value,
        )

    def transaction(self):
        return _FakeTransaction(self.tx_events)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_mock_storage(monkeypatch, conn_factory) -> PgVectorStorage:
    storage = object.__new__(PgVectorStorage)
    storage.dim = 1024
    storage.conn_info = "mock"
    monkeypatch.setattr(storage, "_get_connection", conn_factory)
    return storage


# ---------------------------------------------------------------------------
# T1-01: Freshness Filter Default & Malformed Dates
# ---------------------------------------------------------------------------

class TestFreshnessFilterDefaults:
    def test_default_close_within_days_is_none_keeps_15d_and_30d_active(self):
        now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
        for delta in (15, 30):
            job = JobPosting(
                id=f"j:{delta}",
                source="topcv",
                original_id=str(delta),
                url=f"https://example.com/{delta}",
                title="Backend Engineer",
                company_name="Acme",
                expired_date=(now + timedelta(days=delta)).isoformat(),
                is_closed=False,
            )
            active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now)
            assert active is True
            assert reason == "Active"

    def test_explicit_close_within_days_7_rejects_10d_expiry(self):
        now = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
        job = JobPosting(
            id="j:10d",
            source="topcv",
            original_id="10d",
            url="https://example.com/10d",
            title="Backend Engineer",
            company_name="Acme",
            expired_date=(now + timedelta(days=10)).isoformat(),
            is_closed=False,
        )
        active, reason = JobFreshnessFilter.is_active(job, max_age_days=30, now=now, close_within_days=7)
        assert active is False
        assert "outside +7d window" in reason

    @pytest.mark.parametrize(
        "garbage",
        [
            None,
            "",
            "   ",
            "N/A",
            "99/99/9999",
            "🔥",
            "x" * 5000,
            "99999999999999999 days ago",
            "99999999999999999 hours ago",
        ],
    )
    def test_parse_date_string_handles_malformed_inputs_without_crashing(self, garbage):
        assert parse_date_string(garbage) is None


# ---------------------------------------------------------------------------
# T1-05: normalize_job_status & query_knn_cosine Status Isolation
# ---------------------------------------------------------------------------

class TestStatusFilterAndKNN:
    def test_valid_statuses_constant(self):
        assert VALID_JOB_STATUSES == {"RECRUITING", "EXPIRED", "ALL"}

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (None, "RECRUITING"),
            ("", "RECRUITING"),
            ("   ", "RECRUITING"),
            ("recruiting", "RECRUITING"),
            (" RECRUITING ", "RECRUITING"),
            ("expired", "EXPIRED"),
            (" Expired ", "EXPIRED"),
            ("all", "ALL"),
            ("ALL", "ALL"),
        ],
    )
    def test_normalize_job_status_valid(self, raw, expected):
        assert normalize_job_status(raw) == expected

    @pytest.mark.parametrize("invalid", ["OPEN", "CLOSED", "ACTIVE", "123", "RECRUITING; DROP TABLE jobs", 123])
    def test_normalize_job_status_invalid_raises(self, invalid):
        with pytest.raises(ValueError):
            normalize_job_status(invalid)

    def test_query_knn_cosine_fallback_deduplicates_and_caps_top_k(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        cols = [("id",), ("title",), ("is_closed",), ("expired_date",), ("similarity",)]
        primary_rows = [("job:1", "Python Dev", 0, "2026-12-01", 0.95)]
        fallback_rows = [
            ("job:1", "Python Dev", 0, "2026-12-01", 0.95),  # duplicate of primary
            ("job:2", "Backend Dev", 0, "2026-12-02", 0.85),
            ("job:3", "Extra Dev", 0, "2026-12-03", 0.80),
        ]

        storage = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(
                executed=executed,
                fetchall_queue=[primary_rows, fallback_rows],
                descriptions_queue=[cols, cols],
            ),
        )
        results = storage.query_knn_cosine(
            query_vector=[0.1] * 4,
            top_k=2,
            locations="Hà Nội",
            strict_filters=False,
            status="RECRUITING",
        )
        assert [r["id"] for r in results] == ["job:1", "job:2"]
        assert all(r["is_closed"] == 0 for r in results)

    def test_query_knn_cosine_invalid_status_raises_before_db(self, monkeypatch):
        called = False

        def _should_not_connect(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("DB should not be queried on invalid status")

        storage = _make_mock_storage(monkeypatch, _should_not_connect)
        with pytest.raises(ValueError):
            storage.query_knn_cosine(query_vector=[0.1] * 4, status="INVALID")
        assert called is False

    @pytest.mark.parametrize(
        "status,expected_clause,forbidden_clause",
        [
            ("RECRUITING", "is_closed = 0", "is_closed = 1"),
            ("expired", "is_closed = 1", "is_closed = 0"),
            ("ALL", None, "is_closed ="),
        ],
    )
    def test_query_knn_cosine_applies_status_to_primary_and_fallback(
        self, monkeypatch, status, expected_clause, forbidden_clause
    ):
        executed: List[Tuple[str, Any]] = []
        cols = [("id",), ("title",), ("is_closed",), ("expired_date",), ("similarity",)]

        def _conn(*args, **kwargs):
            return _FakeConn(
                executed=executed,
                fetchall_queue=[[], []],
                descriptions_queue=[cols, cols],
            )

        storage = _make_mock_storage(monkeypatch, _conn)
        results = storage.query_knn_cosine(
            query_vector=[0.1] * 4,
            top_k=5,
            locations=["Hồ Chí Minh"],
            strict_filters=False,
            status=status,
        )
        assert results == []
        assert len(executed) == 2, "Expected both primary and fallback queries"

        for idx, (sql, _) in enumerate(executed):
            select_head = sql.split("FROM jobs")[0]
            where_body = sql.split("WHERE", 1)[1]
            assert "is_closed" in select_head, f"Query {idx} missing is_closed in SELECT"
            assert "expired_date" in select_head, f"Query {idx} missing expired_date in SELECT"
            if expected_clause:
                assert expected_clause in where_body, f"Query {idx} missing '{expected_clause}'"
            if forbidden_clause:
                assert forbidden_clause not in where_body, f"Query {idx} unexpectedly contained '{forbidden_clause}'"


# ---------------------------------------------------------------------------
# Schema DDL (_init_db)
# ---------------------------------------------------------------------------

class TestInitDbSchema:
    def test_init_db_adds_expired_at_users_and_user_cvs_tables(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        fake_conn = _FakeConn(executed=executed, fetchone_queue=[(1024,)])

        storage = object.__new__(PgVectorStorage)
        storage.dim = 1024
        storage.conn_info = "mock"
        monkeypatch.setattr(storage, "_get_connection", lambda **kwargs: fake_conn)
        monkeypatch.setattr("services.storage.pgvector_storage.register_vector", lambda conn: None)

        storage._init_db()

        all_sql = "\n".join(sql for sql, _ in executed)
        assert "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS expired_at TIMESTAMPTZ" in all_sql
        assert "CREATE INDEX IF NOT EXISTS idx_pg_jobs_expired_at ON jobs (expired_at) WHERE is_closed = 1" in all_sql
        assert "CREATE TABLE IF NOT EXISTS users" in all_sql
        assert "CREATE INDEX IF NOT EXISTS idx_users_email ON users (email)" in all_sql
        assert "CREATE TABLE IF NOT EXISTS user_cvs" in all_sql
        assert "CREATE INDEX IF NOT EXISTS idx_user_cvs_user_id ON user_cvs (user_id, uploaded_at DESC)" in all_sql
        assert "CREATE INDEX IF NOT EXISTS idx_user_cvs_user_sha ON user_cvs (user_id, sha256)" in all_sql
        assert "ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS embedding vector(1024)" in all_sql
        assert "ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS locations TEXT[] DEFAULT '{}'" in all_sql
        assert "ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS experience_years DOUBLE PRECISION" in all_sql
        assert "ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS summary_text TEXT DEFAULT ''" in all_sql
        assert "ALTER TABLE user_cvs ADD COLUMN IF NOT EXISTS raw_text_length INTEGER DEFAULT 0" in all_sql
        assert "UPDATE jobs SET locations = " in all_sql
        assert "regexp_replace(" in all_sql
        assert "Ho Chi Minh" in all_sql
        assert "Hồ Chí Minh" in all_sql
        assert "WHERE locations IS NOT NULL AND locations ~*" in all_sql


# ---------------------------------------------------------------------------
# T1-05 & T4-02: mark_expired_jobs & prune_expired_jobs
# ---------------------------------------------------------------------------

class TestExpirySweepAndPruning:
    def test_mark_expired_jobs_updates_past_dates_skips_malformed_and_backfills(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        tx_events: List[str] = []
        now = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        rows = [
            ("job:past-iso", "2026-10-10T00:00:00Z"),
            ("job:past-vn", "01/10/2026"),
            ("job:future", "2026-11-01T00:00:00Z"),
            ("job:garbage-1", "N/A"),
            ("job:garbage-2", "99/99/9999"),
            ("job:garbage-3", "🔥" * 50),
            ("job:garbage-4", "a" * 5000),
        ]

        def _conn(*args, **kwargs):
            return _FakeConn(
                executed=executed,
                tx_events=tx_events,
                fetchall_queue=[rows],
            )

        storage = _make_mock_storage(monkeypatch, _conn)
        marked = storage.mark_expired_jobs(now=now)

        assert marked == 2
        assert tx_events == ["tx_enter", "tx_exit_ok"]

        # Verify SELECT query scans only open jobs with non-empty expired_date
        select_sql, _ = executed[0]
        assert "is_closed = 0" in select_sql
        assert "expired_date IS NOT NULL" in select_sql

        # Verify UPDATE executemany only targets the 2 genuinely expired jobs
        update_sql, update_params = executed[1]
        assert "is_closed = 1" in update_sql
        assert "COALESCE(expired_at" in update_sql
        expired_ids = [p[1] for p in update_params]
        assert expired_ids == ["job:past-iso", "job:past-vn"]
        assert all(isinstance(p[0], datetime) and p[0] < now for p in update_params)

        # Verify backfill query runs for already-closed rows with NULL expired_at
        backfill_sql, _ = executed[2]
        assert "is_closed = 1" in backfill_sql
        assert "expired_at IS NULL" in backfill_sql

    def test_mark_expired_jobs_no_expired_rows_still_backfills(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        tx_events: List[str] = []
        now = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        def _conn(*args, **kwargs):
            return _FakeConn(
                executed=executed,
                tx_events=tx_events,
                fetchall_queue=[[("job:future", "2026-12-01")]],
            )

        storage = _make_mock_storage(monkeypatch, _conn)
        marked = storage.mark_expired_jobs(now=now)

        assert marked == 0
        assert tx_events == ["tx_enter", "tx_exit_ok"]
        assert any("expired_at IS NULL" in sql for sql, _ in executed)

    def test_mark_expired_jobs_forwards_now_and_keeps_future_remaining_phrases_active(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        tx_events: List[str] = []
        now = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        rows = [
            ("job:rem-15d", "Còn 15 ngày"),
            ("job:rem-35d", "Còn 35 ngày để ứng tuyển"),
            ("job:rem-10d-en", "10 days left"),
            ("job:past-2d", "2 ngày trước"),
        ]
        storage = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=executed, tx_events=tx_events, fetchall_queue=[rows]),
        )
        marked = storage.mark_expired_jobs(now=now)
        assert marked == 1
        update_sql, update_params = executed[1]
        assert "is_closed = 1" in update_sql
        assert update_params == [(now - timedelta(days=2), "job:past-2d")]

    def test_save_batch_upsert_updates_dates_and_clears_expired_at_on_reopen(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        tx_events: List[str] = []
        storage = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=executed, tx_events=tx_events),
        )
        job = {
            "id": "job:renewed",
            "source": "topcv",
            "original_id": "renewed",
            "url": "https://example.com/renewed",
            "title": "Backend Engineer",
            "company_name": "Acme",
            "locations": ["Ho Chi Minh, District 7", "Ha Noi"],
            "is_closed": 0,
            "posted_date": "2026-10-15",
            "expired_date": "2026-11-15",
            "crawled_at": "2026-10-15T12:00:00Z",
        }
        assert storage.save_batch([(job, None, "")]) == 1
        sql, batch_rows = executed[0]
        assert batch_rows[0]["locations"] == "Hồ Chí Minh, District 7, Hà Nội"
        assert "posted_date = COALESCE(NULLIF(EXCLUDED.posted_date, ''), jobs.posted_date)" in sql
        assert "expired_date = COALESCE(NULLIF(EXCLUDED.expired_date, ''), jobs.expired_date)" in sql
        assert "crawled_at = EXCLUDED.crawled_at" in sql
        assert "WHEN EXCLUDED.is_closed = 0 THEN NULL" in sql
        assert "ELSE COALESCE(jobs.expired_at, CURRENT_TIMESTAMP)" in sql

    def test_prune_expired_jobs_rejects_negative_days(self, monkeypatch):
        storage = _make_mock_storage(monkeypatch, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no DB")))
        with pytest.raises(ValueError):
            storage.prune_expired_jobs(older_than_days=-1)

    def test_prune_expired_jobs_deletes_strictly_closed_older_than_cutoff(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        tx_events: List[str] = []
        now = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        def _conn(*args, **kwargs):
            return _FakeConn(executed=executed, tx_events=tx_events, rowcount_value=4)

        storage = _make_mock_storage(monkeypatch, _conn)
        deleted = storage.prune_expired_jobs(older_than_days=30, now=now)

        assert deleted == 4
        assert tx_events == ["tx_enter", "tx_exit_ok"]
        assert len(executed) == 1
        sql, params = executed[0]
        assert "DELETE FROM jobs" in sql
        assert "is_closed = 1" in sql
        assert "expired_at IS NOT NULL" in sql
        assert "expired_at < %s" in sql
        assert params == (now - timedelta(days=30),)

    def test_prune_expired_jobs_allows_zero_days_and_naive_datetime(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        naive_now = datetime(2026, 10, 15, 12, 0, 0)

        storage = _make_mock_storage(
            monkeypatch, lambda *a, **kw: _FakeConn(executed=executed, rowcount_value=1)
        )
        assert storage.prune_expired_jobs(older_than_days=0, now=naive_now) == 1
        assert executed[0][1] == (naive_now.replace(tzinfo=timezone.utc),)

        with pytest.raises(ValueError):
            storage.prune_expired_jobs(older_than_days=True)


# ---------------------------------------------------------------------------
# T1-05 & T4-01: User Tracking & User CV Metadata Methods
# ---------------------------------------------------------------------------

class TestUserAndCVMetadataStorage:
    @pytest.mark.parametrize("bad_id", ["", "   ", "\x00\x00", None])
    def test_upsert_user_rejects_empty_user_id(self, monkeypatch, bad_id):
        storage = _make_mock_storage(monkeypatch, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no DB")))
        with pytest.raises(ValueError):
            storage.upsert_user(bad_id)

    def test_upsert_user_normalizes_clamps_and_uses_parameterized_on_conflict(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        storage = _make_mock_storage(monkeypatch, lambda *a, **kw: _FakeConn(executed=executed))

        raw_uid = "  " + ("u" * 200) + "\x00"
        raw_email = "  Dev.User+" + ("e" * 400) + "@Gmail.com\x00 "
        raw_role = "  CANDIDATE_" + ("r" * 100) + "\x00"

        ok = storage.upsert_user(raw_uid, email=raw_email, role=raw_role)
        assert ok is True
        assert len(executed) == 1
        sql, params = executed[0]
        assert "INSERT INTO users" in sql
        assert "ON CONFLICT (user_id) DO UPDATE" in sql
        assert "request_count = users.request_count + 1" in sql
        assert "COALESCE(NULLIF(EXCLUDED.email, ''), users.email)" in sql
        assert "COALESCE(NULLIF(EXCLUDED.role, ''), users.role)" in sql

        assert len(params["user_id"]) == 128
        assert "\x00" not in params["user_id"]
        assert len(params["email"]) == 320
        assert params["email"] == params["email"].lower()
        assert params["email"].startswith("dev.user+")
        assert "\x00" not in params["email"]
        assert len(params["role"]) == 64
        assert "\x00" not in params["role"]

    def test_get_user_returns_dict_or_none(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        ts = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
        cols = [("user_id",), ("email",), ("role",), ("first_seen_at",), ("last_seen_at",), ("request_count",)]

        def _conn(*args, **kwargs):
            return _FakeConn(
                executed=executed,
                fetchone_queue=[("usr-1", "a@gmail.com", "CANDIDATE", ts, ts, 3)],
                descriptions_queue=[cols],
            )

        storage = _make_mock_storage(monkeypatch, _conn)
        user = storage.get_user("usr-1")
        assert user == {
            "user_id": "usr-1",
            "email": "a@gmail.com",
            "role": "CANDIDATE",
            "first_seen_at": ts,
            "last_seen_at": ts,
            "request_count": 3,
        }

        storage_missing = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=[], fetchone_queue=[None], descriptions_queue=[cols]),
        )
        assert storage_missing.get_user("missing") is None
        assert storage_missing.get_user("   ") is None

    def test_save_list_get_user_cv(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        storage = _make_mock_storage(monkeypatch, lambda *a, **kw: _FakeConn(executed=executed))

        cv_id = storage.save_user_cv(
            {
                "cv_id": "abc123",
                "user_id": "usr-1",
                "original_filename": "resume.pdf",
                "stored_path": "usr-1/abc123.pdf",
                "content_type": "application/pdf",
                "file_size": 1024,
                "sha256": "f" * 64,
                "inferred_role": "software",
                "inferred_level": "Senior",
                "skills": ["Python", "FastAPI"],
            }
        )
        assert cv_id == "abc123"
        assert "INSERT INTO user_cvs" in executed[0][0]
        assert executed[0][1]["skills"] == "Python, FastAPI"

        cols = [
            ("cv_id",),
            ("user_id",),
            ("original_filename",),
            ("stored_path",),
            ("content_type",),
            ("file_size",),
            ("sha256",),
            ("inferred_role",),
            ("inferred_level",),
            ("skills",),
            ("uploaded_at",),
        ]
        ts = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
        row = ("abc123", "usr-1", "resume.pdf", "usr-1/abc123.pdf", "application/pdf", 1024, "f" * 64, "software", "Senior", "Python, FastAPI", ts)

        storage_list = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=[], fetchall_queue=[[row]], descriptions_queue=[cols]),
        )
        listed = storage_list.list_user_cvs("usr-1", limit=10)
        assert len(listed) == 1
        assert listed[0]["cv_id"] == "abc123"

        storage_get = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=[], fetchone_queue=[row], descriptions_queue=[cols]),
        )
        fetched = storage_get.get_user_cv("abc123")
        assert fetched is not None
        assert fetched["stored_path"] == "usr-1/abc123.pdf"

        assert storage_list.list_user_cvs("   ") == []
        assert storage_get.get_user_cv("") is None
        storage_none = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(executed=[], fetchone_queue=[None], descriptions_queue=[cols]),
        )
        assert storage_none.get_user_cv("missing") is None

    def test_save_user_cv_rejects_missing_required_fields(self, monkeypatch):
        storage = _make_mock_storage(monkeypatch, lambda *a, **kw: _FakeConn(executed=[]))
        with pytest.raises(ValueError):
            storage.save_user_cv({"cv_id": "", "user_id": "usr-1", "original_filename": "a.pdf", "stored_path": "a/b.pdf"})
        with pytest.raises(ValueError):
            storage.save_user_cv({"cv_id": "123", "user_id": "", "original_filename": "a.pdf", "stored_path": "a/b.pdf"})

    def test_find_user_cv_by_sha256_and_count_user_cvs(self, monkeypatch):
        cols = [
            ("cv_id",),
            ("user_id",),
            ("original_filename",),
            ("stored_path",),
            ("content_type",),
            ("file_size",),
            ("sha256",),
            ("inferred_role",),
            ("inferred_level",),
            ("skills",),
            ("uploaded_at",),
        ]
        ts = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
        sha = "a" * 64
        row = ("cv1", "usr-1", "resume.txt", "usr-1/cv1.txt", "text/plain", 42, sha, "software", "Senior", "Python", ts)

        executed: List[Tuple[str, Any]] = []
        fetchone_q: List[Optional[Tuple[Any, ...]]] = [row, None, (3,)]
        desc_q: List[List[Tuple[str]]] = [cols, cols, [("count",)]]
        storage = _make_mock_storage(
            monkeypatch,
            lambda *a, **kw: _FakeConn(
                executed=executed,
                fetchone_queue=fetchone_q,
                descriptions_queue=desc_q,
            ),
        )
        found = storage.find_user_cv_by_sha256("usr-1", sha.upper())
        assert found is not None
        assert found["cv_id"] == "cv1"
        assert executed[0][1] == ("usr-1", sha)

        assert storage.find_user_cv_by_sha256("usr-1", "b" * 64) is None
        assert storage.find_user_cv_by_sha256("", sha) is None
        assert storage.find_user_cv_by_sha256("usr-1", "") is None
        assert storage.find_user_cv_by_sha256(None, sha) is None  # type: ignore[arg-type]

        assert storage.count_user_cvs("usr-1") == 3
        assert storage.count_user_cvs("   ") == 0
        assert storage.count_user_cvs(None) == 0  # type: ignore[arg-type]

    def test_save_update_latest_and_list_user_cv_profile_fields_unit(self, monkeypatch):
        from pgvector import Vector

        conn_kwargs_log: List[dict] = []
        executed: List[Tuple[str, Any]] = []

        def _conn(**kwargs):
            conn_kwargs_log.append(kwargs)
            return _FakeConn(executed=executed, rowcount_value=1)

        storage = _make_mock_storage(monkeypatch, _conn)
        cv_id = storage.save_user_cv(
            {
                "cv_id": "cv-prof-1",
                "user_id": "usr-prof",
                "original_filename": "resume.pdf",
                "stored_path": "usr-prof/cv-prof-1.pdf",
                "file_size": 2048,
                "sha256": "c" * 64,
                "inferred_role": "software",
                "inferred_level": "Senior",
                "skills": ["Python", "PostgreSQL"],
                "locations": [" Hồ Chí Minh ", "", "Remote"],
                "experience_years": 5.5,
                "summary_text": "S" * 5000,
                "raw_text_length": 4321,
                "embedding": [0.1, 0.2, 0.3],
            }
        )
        assert cv_id == "cv-prof-1"
        assert conn_kwargs_log[-1]["register_vec"] is True
        save_sql, save_params = executed[-1]
        assert "embedding" in save_sql and "locations" in save_sql
        assert isinstance(save_params["embedding"], Vector)
        assert save_params["locations"] == ["Hồ Chí Minh", "Remote"]
        assert save_params["experience_years"] == 5.5
        assert len(save_params["summary_text"]) == 4000
        assert save_params["raw_text_length"] == 4321

        # update_user_cv_profile with touch_uploaded_at=True
        updated = storage.update_user_cv_profile(
            cv_id="cv-prof-1",
            inferred_role="data",
            inferred_level="Lead",
            skills=["SQL", "Spark"],
            locations=["Hà Nội"],
            experience_years=7.0,
            summary_text="Lead Data Engineer",
            raw_text_length=2500,
            embedding=[0.4, 0.5, 0.6],
            touch_uploaded_at=True,
        )
        assert updated is True
        assert conn_kwargs_log[-1]["register_vec"] is True
        upd_sql, upd_params = executed[-1]
        assert "embedding = COALESCE(%(embedding)s, embedding)" in upd_sql
        assert "uploaded_at = CURRENT_TIMESTAMP" in upd_sql
        assert isinstance(upd_params["embedding"], Vector)

        # update_user_cv_profile with touch_uploaded_at=False
        storage.update_user_cv_profile(cv_id="cv-prof-1", touch_uploaded_at=False)
        assert "uploaded_at = CURRENT_TIMESTAMP" not in executed[-1][0]
        assert storage.update_user_cv_profile(cv_id="   ") is False
        assert storage.update_user_cv_profile(cv_id=None) is False  # type: ignore[arg-type]

        # get_latest_user_cv normalizes embedding string & locations
        ts = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
        latest_cols = [
            ("cv_id",),
            ("user_id",),
            ("original_filename",),
            ("stored_path",),
            ("content_type",),
            ("file_size",),
            ("sha256",),
            ("inferred_role",),
            ("inferred_level",),
            ("skills",),
            ("locations",),
            ("experience_years",),
            ("summary_text",),
            ("raw_text_length",),
            ("embedding",),
            ("uploaded_at",),
        ]
        latest_row = (
            "cv-prof-1",
            "usr-prof",
            "resume.pdf",
            "usr-prof/cv-prof-1.pdf",
            "application/pdf",
            2048,
            "c" * 64,
            "data",
            "Lead",
            "SQL, Spark",
            ["Hà Nội"],
            7.0,
            "Lead Data Engineer",
            2500,
            "[0.4,0.5,0.6]",
            ts,
        )
        latest_conn_kwargs: List[dict] = []
        storage_latest = _make_mock_storage(
            monkeypatch,
            lambda **kw: (
                latest_conn_kwargs.append(kw)
                or _FakeConn(executed=[], fetchone_queue=[latest_row, None], descriptions_queue=[latest_cols, latest_cols])
            ),
        )
        latest = storage_latest.get_latest_user_cv("usr-prof")
        assert latest is not None
        assert latest_conn_kwargs[0]["register_vec"] is True
        assert latest["embedding"] == [0.4, 0.5, 0.6]
        assert latest["locations"] == ["Hà Nội"]
        assert latest["experience_years"] == 7.0
        assert storage_latest.get_latest_user_cv("  ") is None
        assert storage_latest.get_latest_user_cv(None) is None  # type: ignore[arg-type]

        # list_user_cvs uses register_vec=False and returns has_embedding without raw vector
        list_cols = [
            ("cv_id",),
            ("user_id",),
            ("original_filename",),
            ("stored_path",),
            ("content_type",),
            ("file_size",),
            ("sha256",),
            ("inferred_role",),
            ("inferred_level",),
            ("skills",),
            ("locations",),
            ("experience_years",),
            ("summary_text",),
            ("raw_text_length",),
            ("has_embedding",),
            ("uploaded_at",),
        ]
        list_row = (
            "cv-prof-1",
            "usr-prof",
            "resume.pdf",
            "usr-prof/cv-prof-1.pdf",
            "application/pdf",
            2048,
            "c" * 64,
            "data",
            "Lead",
            "SQL, Spark",
            ["Hà Nội"],
            7.0,
            "Lead Data Engineer",
            2500,
            True,
            ts,
        )
        list_conn_kwargs: List[dict] = []
        list_executed: List[Tuple[str, Any]] = []
        storage_list = _make_mock_storage(
            monkeypatch,
            lambda **kw: (
                list_conn_kwargs.append(kw)
                or _FakeConn(executed=list_executed, fetchall_queue=[[list_row]], descriptions_queue=[list_cols])
            ),
        )
        rows = storage_list.list_user_cvs("usr-prof")
        assert list_conn_kwargs[0]["register_vec"] is False
        assert "(embedding IS NOT NULL) AS has_embedding" in list_executed[0][0]
        assert rows[0]["has_embedding"] is True
        assert "embedding" not in rows[0]


# ---------------------------------------------------------------------------
# _coerce_vector, CONFIGURED_PLATFORMS, and get_crawl_summary Unit Tests
# ---------------------------------------------------------------------------

class TestCoerceVectorAndCrawlSummaryUnit:
    def test_configured_platforms_has_13_expected_sources(self):
        expected = (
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
        assert CONFIGURED_PLATFORMS == expected
        assert len(CONFIGURED_PLATFORMS) == 13

    def test_coerce_vector_valid_and_edge_cases(self):
        import numpy as np
        from pgvector import Vector

        assert _coerce_vector(None) is None
        assert _coerce_vector([0.1, 2, -0.5]) == [0.1, 2.0, -0.5]
        assert _coerce_vector((1, 2.5)) == [1.0, 2.5]
        assert _coerce_vector(np.array([0.25, -0.75], dtype=np.float32)) == pytest.approx([0.25, -0.75])
        assert _coerce_vector(Vector([0.5, 0.25])) == pytest.approx([0.5, 0.25])
        assert _coerce_vector("[0.1,0.2,-0.3]") == [0.1, 0.2, -0.3]
        assert _coerce_vector(" [ 1.5 , 2.5 ] ") == [1.5, 2.5]

        for bad in (
            "",
            "   ",
            "[]",
            "not-a-vector",
            "[0.1, abc]",
            "[NaN, 0.1]",
            "[inf]",
            "[-inf]",
            [],
            (),
            123,
            3.14,
            True,
            {"a": 1},
            [True, False],
            [float("nan")],
            [float("inf")],
            np.array(1.0),
            np.array([[1.0, 2.0]]),
        ):
            assert _coerce_vector(bad) is None

    def test_get_crawl_summary_empty_db_zero_division_guard_and_single_conn(self, monkeypatch):
        executed: List[Tuple[str, Any]] = []
        conn_calls: List[dict] = []

        def _conn(**kwargs):
            conn_calls.append(kwargs)
            return _FakeConn(
                executed=executed,
                fetchone_queue=[
                    (0, 0, 0, 0, 0, 0, 0),
                    (0, None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                    tuple([0] * (len(CANONICAL_LOCATIONS) * 3)),
                ],
                fetchall_queue=[[], [], [], [], [], [], [], []],
            )

        storage = _make_mock_storage(monkeypatch, _conn)
        summary = storage.get_crawl_summary()

        assert len(conn_calls) == 1
        assert conn_calls[0]["register_vec"] is False
        assert conn_calls[0]["statement_timeout_ms"] == 10000

        expected_top_keys = {
            "generated_at",
            "status_filter",
            "overview",
            "freshness",
            "data_completeness",
            "salary_stats",
            "by_platform",
            "by_level",
            "by_location",
            "by_role_category",
            "by_employment_type",
            "top_companies",
            "top_skills",
        }
        assert set(summary.keys()) == expected_top_keys
        assert summary["status_filter"] == "ALL"
        assert summary["generated_at"].endswith("Z")

        ov = summary["overview"]
        assert ov["total_jobs"] == 0
        assert ov["embedding_coverage_pct"] == 0.0
        assert ov["active_platforms"] == 0
        assert ov["configured_platforms"] == 13

        assert summary["freshness"]["earliest_crawled_at"] is None
        assert summary["freshness"]["latest_crawled_at"] is None
        assert summary["freshness"]["latest_embedded_at"] is None
        assert summary["freshness"]["daily_crawl_trend"] == []

        for field in (
            "with_salary_numeric",
            "with_negotiable_salary",
            "with_description",
            "with_requirements",
            "with_skills",
            "with_posted_date",
            "with_expired_date",
            "with_company_logo",
        ):
            assert summary["data_completeness"][field] == {"count": 0, "pct": 0.0}

        assert len(summary["by_platform"]) == 13
        assert {p["platform"] for p in summary["by_platform"]} == set(CONFIGURED_PLATFORMS)
        assert all(p["total"] == 0 and p["latest_crawled_at"] is None for p in summary["by_platform"])
        assert [loc["value"] for loc in summary["by_location"]] == list(CANONICAL_LOCATIONS)
        assert all(loc["total"] == 0 for loc in summary["by_location"])
        assert summary["salary_stats"] == []
        assert summary["top_companies"] == []
        assert summary["top_skills"] == []

    def test_get_crawl_summary_invalid_status_raises_before_db(self, monkeypatch):
        storage = _make_mock_storage(
            monkeypatch,
            lambda **kw: (_ for _ in ()).throw(AssertionError("DB must not be opened on invalid status")),
        )
        with pytest.raises(ValueError):
            storage.get_crawl_summary(status="INVALID")


# ---------------------------------------------------------------------------
# T1-07: CVFileStorage (Atomic Save, SHA-256, Path Traversal Defense)
# ---------------------------------------------------------------------------

class TestCVFileStorage:
    @pytest.mark.parametrize("ext,ctype", [(".pdf", "application/pdf"), (".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"), (".txt", "text/plain")])
    def test_save_read_delete_valid_cv(self, tmp_path: Path, ext: str, ctype: str):
        store = CVFileStorage(base_dir=tmp_path)
        payload = f"Resume content for {ext}".encode("utf-8")

        meta = store.save_cv(
            raw_bytes=payload,
            user_id="user@gmail.com",
            original_filename=f"My_CV{ext.upper()}",
            content_type=ctype,
        )

        assert len(meta["cv_id"]) == 32
        assert meta["user_id"] == "user@gmail.com"
        assert meta["original_filename"] == f"My_CV{ext.upper()}"
        assert meta["file_size"] == len(payload)
        assert meta["sha256"] == hashlib.sha256(payload).hexdigest()
        assert meta["content_type"] == ctype
        assert not Path(meta["stored_path"]).is_absolute()
        assert meta["stored_path"].endswith(ext)
        assert "/" in meta["stored_path"]

        # Exact bytes round-trip
        assert store.read_cv(meta["stored_path"]) == payload

        # No leftover .tmp files
        assert list(tmp_path.rglob("*.tmp")) == []

        # Delete works and is idempotent
        assert store.delete_cv(meta["stored_path"]) is True
        assert store.delete_cv(meta["stored_path"]) is False
        with pytest.raises(FileNotFoundError):
            store.read_cv(meta["stored_path"])

    def test_save_cv_sanitizes_traversal_filename_and_user_id(self, tmp_path: Path):
        store = CVFileStorage(base_dir=tmp_path)
        payload = b"Safe resume text"

        meta = store.save_cv(
            raw_bytes=payload,
            user_id="../../etc/passwd",
            original_filename="../../etc/shadow\x00.txt",
        )
        saved_file = (tmp_path / meta["stored_path"]).resolve()
        assert saved_file.is_relative_to(tmp_path.resolve())
        assert saved_file.exists()
        assert ".." not in meta["stored_path"]
        assert "\x00" not in meta["original_filename"]
        assert "/" not in meta["original_filename"]
        assert "\\" not in meta["original_filename"]

    def test_save_cv_rejects_empty_oversized_and_invalid_extensions(self, tmp_path: Path):
        store = CVFileStorage(base_dir=tmp_path)

        with pytest.raises(ValueError):
            store.save_cv(b"", "usr-1", "resume.txt")

        with pytest.raises(ValueError):
            store.save_cv(b"x" * (5 * 1024 * 1024 + 1), "usr-1", "huge.pdf")

        for bad_name in ("photo.png", "script.exe", "archive.zip", "noext", "evil.pdf.sh"):
            with pytest.raises(ValueError):
                store.save_cv(b"hello", "usr-1", bad_name)

        # Ensure nothing was written to disk on rejection
        assert list(tmp_path.rglob("*")) == []

    @pytest.mark.parametrize(
        "malicious_path",
        [
            "../outside.txt",
            "../../etc/passwd",
            "/etc/passwd",
            "user/../../outside.txt",
            "user/file.txt\x00.pdf",
            "",
            "   ",
        ],
    )
    def test_read_and_delete_cv_reject_path_traversal(self, tmp_path: Path, malicious_path: str):
        outside = tmp_path.parent / "outside.txt"
        outside.write_bytes(b"secret")
        store = CVFileStorage(base_dir=tmp_path)

        with pytest.raises(ValueError):
            store.read_cv(malicious_path)
        with pytest.raises(ValueError):
            store.delete_cv(malicious_path)

    def test_env_var_default_base_dir(self, tmp_path: Path, monkeypatch):
        env_dir = tmp_path / "env_cvs"
        monkeypatch.setenv("CV_STORAGE_DIR", str(env_dir))
        store = CVFileStorage()
        assert store.base_dir == env_dir.resolve()
        assert env_dir.is_dir()

    def test_save_cv_clamps_long_filename_and_defaults_empty_user_to_guest(self, tmp_path: Path):
        store = CVFileStorage(base_dir=tmp_path)
        long_name = ("a" * 300) + ".pdf"
        meta = store.save_cv(b"%PDF-1.4 test", user_id="   ", original_filename=long_name)
        assert len(meta["original_filename"]) == 255
        assert meta["original_filename"].endswith(".pdf")
        assert meta["user_id"] == "guest"
        assert meta["stored_path"].startswith("guest/")

    def test_read_cv_blocks_symlink_escape(self, tmp_path: Path):
        outside = tmp_path.parent / "secret_target.txt"
        outside.write_bytes(b"top secret")
        store = CVFileStorage(base_dir=tmp_path / "cvs")
        bucket = store.base_dir / "usr1"
        bucket.mkdir(parents=True, exist_ok=True)
        link = bucket / "escape.txt"
        link.symlink_to(outside)

        with pytest.raises(ValueError):
            store.read_cv("usr1/escape.txt")

    def test_quota_helpers_exists_total_bytes_and_control_char_stripping(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CV_MAX_PER_USER", "5")
        monkeypatch.setenv("CV_MAX_TOTAL_BYTES", "50")
        store = CVFileStorage(base_dir=tmp_path)
        assert store.max_per_user == 5
        assert store.max_total_bytes == 50
        assert store.get_total_bytes() == 0

        payload = b"1234567890" * 3  # 30 bytes
        assert CVFileStorage.compute_sha256(payload) == hashlib.sha256(payload).hexdigest()

        meta = store.save_cv(
            raw_bytes=payload,
            user_id="usr\x07-ctrl",
            original_filename="re\x01su\x1bme\x7f.txt",
            content_type="text/plain\x07\x1b\r\n; charset=utf-8\x7f",
        )
        assert meta["original_filename"] == "resume.txt"
        assert meta["content_type"] == "text/plain; charset=utf-8"
        assert meta["user_id"] == "usr-ctrl"
        assert store.exists(meta["stored_path"]) is True
        assert store.exists("usr-ctrl/missing.txt") is False
        assert store.exists("../../etc/passwd") is False
        assert store.get_total_bytes() == 30

        # Second write of 25 bytes exceeds 50-byte total quota -> CVQuotaExceededError
        with pytest.raises(CVQuotaExceededError):
            store.save_cv(b"x" * 25, "usr-ctrl", "second.txt", "text/plain")
        assert store.get_total_bytes() == 30
