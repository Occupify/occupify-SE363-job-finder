import time
import uuid
from datetime import datetime, timezone
import pytest
from crawler.models.job import JobPosting, SalaryInfo
from services.embedder import format_job_text, JobEmbedder
from services.storage import (
    CANONICAL_LOCATIONS,
    CONFIGURED_PLATFORMS,
    PgVectorStorage,
    normalize_location_text,
)


def create_test_job(job_id: str = "1") -> JobPosting:
    return JobPosting(
        id=f"test:{job_id}",
        source="topdev",
        original_id=job_id,
        url=f"https://example.com/{job_id}",
        title="Senior Python Backend Developer",
        company_name="TechCorp Vietnam",
        locations=["Hồ Chí Minh", "Hybrid"],
        salary=SalaryInfo(raw="30-40 triệu", min_value=30000000, max_value=40000000, currency="VND"),
        skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        job_level="Senior",
        experience="3-5 years",
        role_category="software",
        description_text="Building scalable microservices with FastAPI and PostgreSQL.",
        requirements_text="3+ years of Python experience, solid knowledge of relational databases.",
    )


def test_format_job_text():
    job = create_test_job("101")
    text = format_job_text(job)
    assert "Title: Senior Python Backend Developer" in text
    assert "Company: TechCorp Vietnam" in text
    assert "Skills: Python, FastAPI, PostgreSQL, Docker" in text
    assert "Requirements: 3+ years of Python experience" in text

    # Test with raw dict
    d = {"title": "AI Engineer", "skills": "PyTorch, LLM"}
    text_dict = format_job_text(d)
    assert "Title: AI Engineer" in text_dict
    assert "Skills: PyTorch, LLM" in text_dict


def test_job_embedder():
    embedder = JobEmbedder()
    assert embedder.dim == 1024

    job = create_test_job("102")
    records = embedder.embed_jobs([job], batch_size=1)
    assert len(records) == 1
    job_obj, vector, emb_text = records[0]
    assert len(vector) == 1024
    assert "Senior Python Backend Developer" in emb_text


def test_pgvector_storage_integration():
    try:
        storage = PgVectorStorage(dim=1024)
    except Exception as e:
        pytest.skip(f"PostgreSQL container not available: {e}")

    job = create_test_job("9999")
    embedder = JobEmbedder()
    records = embedder.embed_jobs([job], batch_size=1)

    saved = storage.save_batch(records)
    assert saved == 1
    assert "test:9999" in storage.get_existing_ids()
    assert storage.count() >= 1
    assert storage.count_embedded() >= 1


def test_job_searcher_knn():
    from services.search import JobSearcher, search_similar_job_ids

    try:
        searcher = JobSearcher()
        job_ids = searcher.search(query="Python FastAPI Backend", top_k=5)
    except Exception as e:
        pytest.skip(f"PostgreSQL container not available: {e}")

    assert isinstance(job_ids, list)
    assert len(job_ids) > 0
    assert all(isinstance(jid, str) for jid in job_ids)

    # Test helper
    helper_ids = search_similar_job_ids(query="DevOps Kubernetes AWS", top_k=3)
    assert isinstance(helper_ids, list)
    assert len(helper_ids) > 0


def test_pgvector_query_knn_cosine_filters_and_strict_unit(monkeypatch):
    """Unit test verifying SQL filter clauses and strict_filters disabling fallback."""
    executed_queries = []

    class FakeCursor:
        description = [("id",), ("title",), ("similarity",)]

        def execute(self, sql, params=None):
            executed_queries.append((sql, params))

        def fetchall(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    storage = object.__new__(PgVectorStorage)
    storage.dim = 1024
    storage.conn_info = "mock"
    monkeypatch.setattr(storage, "_get_connection", lambda statement_timeout_ms=None: FakeConn())

    # 1. strict_filters=True should run exactly ONE query with location, level, platform filters only
    res_strict = storage.query_knn_cosine(
        query_vector=[0.1] * 1024,
        top_k=5,
        level="Senior",
        locations=["Hồ Chí Minh"],
        platforms=["topdev", "joboko"],
        strict_filters=True,
    )
    assert res_strict == []
    assert len(executed_queries) == 1
    sql_strict, params_strict = executed_queries[0]
    assert sql_strict.count("is_closed = 0") == 1
    assert "is_closed," in sql_strict or "is_closed " in sql_strict.split("FROM jobs")[0]
    assert "expired_date" in sql_strict.split("FROM jobs")[0]
    assert "job_level LIKE %(level_pattern)s" in sql_strict
    assert "title ILIKE" not in sql_strict
    assert "title LIKE" not in sql_strict
    assert "locations LIKE %(loc_pattern_0)s" in sql_strict
    assert "loc_pattern_1" not in sql_strict
    assert "source LIKE %(plat_pattern_0)s" in sql_strict
    assert "source LIKE %(plat_pattern_1)s" in sql_strict
    assert "ILIKE" not in sql_strict
    assert "role_category" not in sql_strict.split("FROM jobs")[0] or "role_pattern" not in sql_strict
    assert "min_salary" not in sql_strict
    assert params_strict["level_pattern"] == "%Senior%"
    assert params_strict["loc_pattern_0"] == "%Hồ Chí Minh%"
    assert params_strict["plat_pattern_0"] == "%topdev%"
    assert params_strict["plat_pattern_1"] == "%joboko%"

    # 1b. Multi-choice level + locations + platforms use exact LIKE OR groups with zero synonym expansion
    executed_queries.clear()
    storage.query_knn_cosine(
        query_vector=[0.1] * 1024,
        top_k=5,
        level=["Middle", "Senior"],
        locations=["Ho Chi Minh", "Ha Noi"],
        platforms=["vietnamworks", "topdev"],
        strict_filters=True,
    )
    assert len(executed_queries) == 1
    sql_multi, params_multi = executed_queries[0]
    assert "(job_level LIKE %(level_pattern_0)s OR job_level LIKE %(level_pattern_1)s)" in sql_multi
    assert "(locations LIKE %(loc_pattern_0)s OR locations LIKE %(loc_pattern_1)s)" in sql_multi
    assert "(source LIKE %(plat_pattern_0)s OR source LIKE %(plat_pattern_1)s)" in sql_multi
    assert "ILIKE" not in sql_multi
    assert "title" not in sql_multi.split("WHERE")[1]
    assert params_multi["level_pattern_0"] == "%Middle%"
    assert params_multi["level_pattern_1"] == "%Senior%"
    assert params_multi["loc_pattern_0"] == "%Ho Chi Minh%"
    assert params_multi["loc_pattern_1"] == "%Ha Noi%"
    assert "loc_pattern_2" not in params_multi

    # 2. strict_filters=False should execute fallback query when results < top_k, preserving status filter
    executed_queries.clear()
    storage.query_knn_cosine(
        query_vector=[0.1] * 4,
        top_k=5,
        platforms="vietnamworks",
        strict_filters=False,
    )
    assert len(executed_queries) == 2
    fallback_sql, _ = executed_queries[1]
    assert "is_closed = 0" in fallback_sql
    assert "expired_date" in fallback_sql.split("FROM jobs")[0]


def test_canonical_locations_deduplicated_and_normalize_location_text():
    """Verify CANONICAL_LOCATIONS has 9 unique entries and normalize_location_text is idempotent & ReDoS-safe."""
    expected_canonical = (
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
    assert CANONICAL_LOCATIONS == expected_canonical
    assert len(CANONICAL_LOCATIONS) == 9
    assert len(set(CANONICAL_LOCATIONS)) == 9
    for forbidden in ("Ho Chi Minh", "Ha Noi", "Da Nang"):
        assert forbidden not in CANONICAL_LOCATIONS

    cases = [
        ("Ho Chi Minh", "Hồ Chí Minh"),
        ("ho chi minh, District 7", "Hồ Chí Minh, District 7"),
        ("Ha Noi", "Hà Nội"),
        ("Hanoi / HCMC", "Hà Nội / HCMC"),
        ("HA NOI, Cau Giay", "Hà Nội, Cau Giay"),
        ("Da Nang", "Đà Nẵng"),
        ("Danang", "Đà Nẵng"),
        ("Can Tho", "Cần Thơ"),
        ("Hai Phong", "Hải Phòng"),
        ("Binh Duong", "Bình Dương"),
        ("Bac Ninh", "Bắc Ninh"),
        ("Dong Nai", "Đồng Nai"),
        ("Hồ Chí Minh, Hà Nội, Đà Nẵng, 123 Le Loi Street", "Hồ Chí Minh, Hà Nội, Đà Nẵng, 123 Le Loi Street"),
        ("Hanoian developer in Danang", "Hanoian developer in Đà Nẵng"),
        ("", ""),
        (None, ""),
    ]
    for raw, expected in cases:
        result = normalize_location_text(raw)
        assert result == expected
        # Idempotency check
        assert normalize_location_text(result) == expected

    # ReDoS safety: 50 KB adversarial string completes cleanly in linear time
    huge_text = ("Ho Chi Minh, Ha Noi, District 7, " * 1600) + ("x" * 2000)
    assert len(huge_text) > 50_000
    t0 = time.perf_counter()
    normalized_huge = normalize_location_text(huge_text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert "Ho Chi Minh" not in normalized_huge
    assert "Ha Noi" not in normalized_huge
    assert "Hồ Chí Minh" in normalized_huge
    assert "Hà Nội" in normalized_huge
    assert elapsed_ms < 100.0, f"normalize_location_text took {elapsed_ms:.1f}ms on 50KB input"


def test_pgvector_query_knn_cosine_default_strict_and_all_platforms_unit(monkeypatch):
    """Verify strict_filters defaults to True and platforms=['all'] omits source LIKE filter."""
    executed_queries = []
    entry_row = [("job:entry-1", "Entry Python Dev", "Entry", "vietnamworks", 0, "2026-12-31", 0.91)]

    class FakeCursor:
        description = [
            ("id",),
            ("title",),
            ("job_level",),
            ("source",),
            ("is_closed",),
            ("expired_date",),
            ("similarity",),
        ]

        def execute(self, sql, params=None):
            executed_queries.append((sql, params))

        def fetchall(self):
            return list(entry_row)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    storage = object.__new__(PgVectorStorage)
    storage.dim = 1024
    storage.conn_info = "mock"
    monkeypatch.setattr(storage, "_get_connection", lambda statement_timeout_ms=None: FakeConn())

    # 1. Default strict_filters=True: 1 Entry match out of top_k=10 MUST NOT trigger fallback query
    res_default = storage.query_knn_cosine(
        query_vector=[0.1] * 4,
        top_k=10,
        level=["Entry"],
    )
    assert len(res_default) == 1
    assert res_default[0]["job_level"] == "Entry"
    assert len(executed_queries) == 1
    assert "job_level LIKE %(level_pattern)s" in executed_queries[0][0]
    assert executed_queries[0][1]["level_pattern"] == "%Entry%"

    # 2. platforms=['all'] and platforms=['all', 'topdev'] omit source LIKE clause completely
    for all_plat in (["all"], ["ALL"], "all", ["all", "topdev"]):
        executed_queries.clear()
        storage.query_knn_cosine(
            query_vector=[0.1] * 4,
            top_k=10,
            platforms=all_plat,
        )
        assert len(executed_queries) == 1
        sql_all, params_all = executed_queries[0]
        assert "source LIKE" not in sql_all
        assert not any(k.startswith("plat_pattern") for k in params_all)

    # 3. Multi-platform selection generates 3 source LIKE OR clauses
    executed_queries.clear()
    storage.query_knn_cosine(
        query_vector=[0.1] * 4,
        top_k=10,
        platforms=["vietnamworks", "topdev", "joboko"],
    )
    assert len(executed_queries) == 1
    sql_multi_plat, params_multi_plat = executed_queries[0]
    assert (
        "(source LIKE %(plat_pattern_0)s OR source LIKE %(plat_pattern_1)s OR source LIKE %(plat_pattern_2)s)"
        in sql_multi_plat
    )
    assert params_multi_plat["plat_pattern_0"] == "%vietnamworks%"
    assert params_multi_plat["plat_pattern_1"] == "%topdev%"
    assert params_multi_plat["plat_pattern_2"] == "%joboko%"


def test_user_cv_profile_and_embedding_live_postgres_roundtrip():
    """Live Postgres roundtrip for user_cvs profile fields, 1024-d embedding, update, and latest-CV ordering."""
    try:
        storage = PgVectorStorage(dim=1024)
    except Exception as e:
        pytest.skip(f"PostgreSQL container not available: {e}")

    suffix = uuid.uuid4().hex[:10]
    user_id = f"test_cv_usr_{suffix}"
    cv_old_id = f"cv_old_{suffix}"
    cv_new_id = f"cv_new_{suffix}"
    sha_old = ("1" * 54) + suffix
    sha_new = ("2" * 54) + suffix
    vec_new = [round(((i % 17) - 8) * 0.05, 4) for i in range(1024)]
    vec_old = [round(((i % 13) - 6) * 0.04, 4) for i in range(1024)]

    try:
        # 1. Save older CV without embedding (backward-compatible minimal record)
        returned_old = storage.save_user_cv(
            {
                "cv_id": cv_old_id,
                "user_id": user_id,
                "original_filename": "old_resume.pdf",
                "stored_path": f"{user_id}/{cv_old_id}.pdf",
                "content_type": "application/pdf",
                "file_size": 1024,
                "sha256": sha_old,
                "inferred_role": "software",
                "inferred_level": "Junior",
                "skills": ["Python"],
            }
        )
        assert returned_old == cv_old_id

        # Ensure distinct uploaded_at ordering between old and new CVs
        time.sleep(0.05)

        # 2. Save newer CV with full profile + 1024-d embedding
        returned_new = storage.save_user_cv(
            {
                "cv_id": cv_new_id,
                "user_id": user_id,
                "original_filename": "new_resume.pdf",
                "stored_path": f"{user_id}/{cv_new_id}.pdf",
                "content_type": "application/pdf",
                "file_size": 4096,
                "sha256": sha_new,
                "inferred_role": "backend",
                "inferred_level": "Senior",
                "skills": ["Python", "FastAPI", "PostgreSQL"],
                "locations": ["Hồ Chí Minh", "Remote"],
                "experience_years": 5.5,
                "summary_text": "Senior Backend Engineer with 5.5 years in distributed systems.",
                "raw_text_length": 3456,
                "embedding": vec_new,
            }
        )
        assert returned_new == cv_new_id

        # 3. get_user_cv + find_user_cv_by_sha256 + get_latest_user_cv return full profile + 1024-d list[float]
        fetched = storage.get_user_cv(cv_new_id)
        assert fetched is not None
        assert fetched["locations"] == ["Hồ Chí Minh", "Remote"]
        assert fetched["experience_years"] == pytest.approx(5.5)
        assert fetched["summary_text"] == "Senior Backend Engineer with 5.5 years in distributed systems."
        assert fetched["raw_text_length"] == 3456
        assert isinstance(fetched["embedding"], list)
        assert len(fetched["embedding"]) == 1024
        assert fetched["embedding"] == pytest.approx(vec_new, abs=1e-5)

        by_sha = storage.find_user_cv_by_sha256(user_id, sha_new.upper())
        assert by_sha is not None
        assert by_sha["cv_id"] == cv_new_id
        assert isinstance(by_sha["embedding"], list)
        assert len(by_sha["embedding"]) == 1024

        latest = storage.get_latest_user_cv(user_id)
        assert latest is not None
        assert latest["cv_id"] == cv_new_id
        assert latest["embedding"] == pytest.approx(vec_new, abs=1e-5)

        # 4. list_user_cvs returns lightweight metadata with has_embedding flag and NO raw vector
        listed = storage.list_user_cvs(user_id, limit=10)
        assert [r["cv_id"] for r in listed] == [cv_new_id, cv_old_id]
        assert listed[0]["has_embedding"] is True
        assert listed[1]["has_embedding"] is False
        assert all("embedding" not in r for r in listed)

        # 5. update_user_cv_profile backfills missing embedding & bumps uploaded_at so cv_old becomes latest
        time.sleep(0.05)
        ok = storage.update_user_cv_profile(
            cv_id=cv_old_id,
            inferred_role="data",
            inferred_level="Middle",
            skills=["SQL", "Spark", "Airflow"],
            locations=["Hà Nội"],
            experience_years=3.5,
            summary_text="Data Engineer building batch & streaming pipelines.",
            raw_text_length=1800,
            embedding=vec_old,
            touch_uploaded_at=True,
        )
        assert ok is True

        latest_after = storage.get_latest_user_cv(user_id)
        assert latest_after is not None
        assert latest_after["cv_id"] == cv_old_id
        assert latest_after["inferred_role"] == "data"
        assert latest_after["inferred_level"] == "Middle"
        assert latest_after["skills"] == "SQL, Spark, Airflow"
        assert latest_after["locations"] == ["Hà Nội"]
        assert latest_after["experience_years"] == pytest.approx(3.5)
        assert latest_after["raw_text_length"] == 1800
        assert isinstance(latest_after["embedding"], list)
        assert len(latest_after["embedding"]) == 1024
        assert latest_after["embedding"] == pytest.approx(vec_old, abs=1e-5)

        # 6. update_user_cv_profile with embedding=None preserves existing embedding (COALESCE)
        prev_uploaded_at = latest_after["uploaded_at"]
        ok2 = storage.update_user_cv_profile(
            cv_id=cv_old_id,
            inferred_role="data-platform",
            embedding=None,
            touch_uploaded_at=False,
        )
        assert ok2 is True
        refetched_old = storage.get_user_cv(cv_old_id)
        assert refetched_old is not None
        assert refetched_old["inferred_role"] == "data-platform"
        assert refetched_old["uploaded_at"] == prev_uploaded_at
        assert refetched_old["embedding"] == pytest.approx(vec_old, abs=1e-5)
    finally:
        with storage._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM user_cvs WHERE user_id = %s;", (user_id,))


def test_get_crawl_summary_live_postgres():
    """Live Postgres verification for get_crawl_summary across statuses, malformed crawled_at, and salary stats."""
    try:
        storage = PgVectorStorage(dim=1024)
    except Exception as e:
        pytest.skip(f"PostgreSQL container not available: {e}")

    suffix = uuid.uuid4().hex[:10]
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    unit_vec = [0.01] * 1024
    extra_board = f"testboard_{suffix}"
    company_rec = f"SummaryAlpha_{suffix}"
    company_exp = f"SummaryBeta_{suffix}"
    job_ids = [
        f"test_sum_rec_{suffix}",
        f"test_sum_exp_{suffix}",
        f"test_sum_badts_{suffix}",
    ]

    records = [
        (
            {
                "id": job_ids[0],
                "source": "topdev",
                "original_id": f"rec_{suffix}",
                "url": f"https://example.com/rec/{suffix}",
                "title": "Senior Backend Engineer",
                "company_name": company_rec,
                "company_logo": "https://example.com/logo.png",
                "locations": "Hồ Chí Minh, Remote",
                "salary_raw": "25 - 40 triệu",
                "salary_currency": "VND",
                "salary_min": 25000000.0,
                "salary_max": 40000000.0,
                "salary_is_negotiable": 0,
                "skills": "Python, FastAPI, Docker",
                "job_level": "Senior",
                "employment_type": "FULL_TIME",
                "role_category": "software",
                "is_closed": 0,
                "description_text": "Build distributed services.",
                "requirements_text": "5+ years Python.",
                "posted_date": "2026-12-01",
                "expired_date": "2026-12-31",
                "crawled_at": now_iso,
            },
            unit_vec,
            "Senior Backend Engineer",
        ),
        (
            {
                "id": job_ids[1],
                "source": "joboko",
                "original_id": f"exp_{suffix}",
                "url": f"https://example.com/exp/{suffix}",
                "title": "Data Engineer",
                "company_name": company_exp,
                "company_logo": "",
                "locations": "Hà Nội",
                "salary_raw": "2000 - 3500 USD",
                "salary_currency": "usd",
                "salary_min": 2000.0,
                "salary_max": 3500.0,
                "salary_is_negotiable": 0,
                "skills": "python, Airflow",
                "job_level": "Middle",
                "employment_type": "CONTRACT",
                "role_category": "data",
                "is_closed": 1,
                "description_text": "Build data pipelines.",
                "requirements_text": "",
                "posted_date": "",
                "expired_date": "2026-01-15",
                "crawled_at": now_iso,
            },
            None,
            "",
        ),
        (
            {
                "id": job_ids[2],
                "source": extra_board,
                "original_id": f"bad_{suffix}",
                "url": f"https://example.com/bad/{suffix}",
                "title": "QA Engineer",
                "company_name": company_rec,
                "locations": "Đà Nẵng",
                "salary_raw": "Thỏa thuận",
                "salary_currency": "",
                "salary_min": None,
                "salary_max": None,
                "salary_is_negotiable": 1,
                "skills": "Playwright, pytest",
                "job_level": "Junior",
                "employment_type": "FULL_TIME",
                "role_category": "qa",
                "is_closed": 0,
                "description_text": "Automated testing.",
                "requirements_text": "2+ years QA.",
                "crawled_at": "2026-02-30 not-a-date",
            },
            None,
            "",
        ),
    ]

    try:
        assert storage.save_batch(records) == 3

        all_sum = storage.get_crawl_summary(status="ALL")
        rec_sum = storage.get_crawl_summary(status="RECRUITING")
        exp_sum = storage.get_crawl_summary(status="EXPIRED")

        expected_keys = {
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
        assert set(all_sum.keys()) == expected_keys
        assert all_sum["status_filter"] == "ALL"
        assert all_sum["generated_at"].endswith("Z")

        # Overview always reflects global DB totals across all statuses
        ov = all_sum["overview"]
        assert ov["total_jobs"] >= 3
        assert ov["total_jobs"] == ov["recruiting_jobs"] + ov["expired_jobs"]
        assert ov["total_jobs"] == ov["embedded_jobs"] + ov["unembedded_jobs"]
        assert ov["unembedded_jobs"] >= 2
        assert ov["configured_platforms"] == 10
        assert 0.0 <= ov["embedding_coverage_pct"] <= 100.0
        assert rec_sum["overview"] == ov
        assert exp_sum["overview"] == ov

        # All 10 configured platforms + extra DB source present and sorted by (-total, platform)
        plat_names = {p["platform"] for p in all_sum["by_platform"]}
        assert set(CONFIGURED_PLATFORMS).issubset(plat_names)
        assert extra_board in plat_names
        assert all_sum["by_platform"] == sorted(
            all_sum["by_platform"], key=lambda x: (-x["total"], x["platform"])
        )
        extra_entry = next(p for p in all_sum["by_platform"] if p["platform"] == extra_board)
        assert extra_entry["total"] == 1
        assert extra_entry["latest_crawled_at"] is None  # malformed crawled_at safely ignored

        # All 9 canonical locations present
        assert [loc["value"] for loc in all_sum["by_location"]] == list(CANONICAL_LOCATIONS)

        # Freshness trend ordered chronologically ASC and monotonic window counts
        fr = all_sum["freshness"]
        trend_dates = [d["date"] for d in fr["daily_crawl_trend"]]
        assert trend_dates == sorted(trend_dates)
        assert len(trend_dates) <= 7
        assert fr["crawled_last_1h"] <= fr["crawled_last_24h"] <= fr["crawled_last_7d"] <= fr["crawled_last_30d"]
        assert fr["crawled_last_1h"] >= 2

        # Salary stats include USD from our expired test row & VND from recruiting row
        all_currencies = {s["currency"]: s for s in all_sum["salary_stats"]}
        assert "VND" in all_currencies
        assert "USD" in all_currencies
        assert all_currencies["USD"]["min_salary"] <= 2000.0
        assert all_currencies["USD"]["max_salary"] >= 3500.0

        # Status scoping checks
        assert exp_sum["status_filter"] == "EXPIRED"
        assert all(p["recruiting"] == 0 for p in exp_sum["by_platform"])
        assert all(lv["recruiting"] == 0 for lv in exp_sum["by_level"])
        assert all(loc["recruiting"] == 0 for loc in exp_sum["by_location"])
        assert any(s["currency"] == "USD" and s["job_count"] >= 1 for s in exp_sum["salary_stats"])

        assert rec_sum["status_filter"] == "RECRUITING"
        assert all(p["expired"] == 0 for p in rec_sum["by_platform"])
        assert all(lv["expired"] == 0 for lv in rec_sum["by_level"])
        assert all(loc["expired"] == 0 for loc in rec_sum["by_location"])
    finally:
        with storage._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE id = ANY(%s);", (job_ids,))


def test_get_crawl_summary_malformed_and_year_zero_crawled_at_live_postgres():
    """Live Postgres regression for _SAFE_CRAWLED_TS_SQL evaluation barrier and year 0000 / non-leap Feb 29 guards."""
    try:
        storage = PgVectorStorage(dim=1024)
    except Exception as e:
        pytest.skip(f"PostgreSQL container not available: {e}")

    suffix = uuid.uuid4().hex[:10]
    bad_board = f"testbadts_{suffix}"
    leap_board = f"testleapts_{suffix}"
    malformed_values = [
        "",
        "not-a-date",
        "0000-01-01",
        "0000-02-29",
        "2025-02-29",
    ]
    job_ids = [f"test_badts_{idx}_{suffix}" for idx in range(len(malformed_values))] + [f"test_leap_{suffix}"]

    records = [
        (
            {
                "id": job_ids[idx],
                "source": bad_board,
                "original_id": f"bad_{idx}_{suffix}",
                "url": f"https://example.com/bad/{idx}/{suffix}",
                "title": f"Malformed TS Job {idx}",
                "company_name": f"BadTSCorp_{suffix}",
                "locations": "Hồ Chí Minh",
                "is_closed": 0,
                "crawled_at": raw_ts,
            },
            None,
            "",
        )
        for idx, raw_ts in enumerate(malformed_values)
    ]
    records.append(
        (
            {
                "id": job_ids[-1],
                "source": leap_board,
                "original_id": f"leap_{suffix}",
                "url": f"https://example.com/leap/{suffix}",
                "title": "Valid Leap Year Job",
                "company_name": f"LeapCorp_{suffix}",
                "locations": "Hà Nội",
                "is_closed": 0,
                "crawled_at": "2024-02-29T12:00:00Z",
            },
            None,
            "",
        )
    )

    try:
        assert storage.save_batch(records) == len(records)

        for status_val in ("ALL", "RECRUITING", "EXPIRED"):
            summary = storage.get_crawl_summary(status=status_val)
            assert summary["status_filter"] == status_val
            if status_val != "EXPIRED":
                bad_entry = next(p for p in summary["by_platform"] if p["platform"] == bad_board)
                assert bad_entry["total"] == len(malformed_values)
                assert bad_entry["latest_crawled_at"] is None
                leap_entry = next(p for p in summary["by_platform"] if p["platform"] == leap_board)
                assert leap_entry["total"] == 1
                assert leap_entry["latest_crawled_at"] == "2024-02-29T12:00:00Z"
    finally:
        with storage._get_connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE id = ANY(%s);", (job_ids,))



