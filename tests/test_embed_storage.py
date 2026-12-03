import time
import pytest
from crawler.models.job import JobPosting, SalaryInfo
from services.embedder import format_job_text, JobEmbedder
from services.storage import CANONICAL_LOCATIONS, PgVectorStorage, normalize_location_text


def create_test_job(job_id: str = "1") -> JobPosting:
    return JobPosting(
        id=f"test:{job_id}",
        source="itviec",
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
        platforms=["itviec", "topcv"],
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
    assert params_strict["plat_pattern_0"] == "%itviec%"
    assert params_strict["plat_pattern_1"] == "%topcv%"

    # 1b. Multi-choice level + locations + platforms use exact LIKE OR groups with zero synonym expansion
    executed_queries.clear()
    storage.query_knn_cosine(
        query_vector=[0.1] * 1024,
        top_k=5,
        level=["Middle", "Senior"],
        locations=["Ho Chi Minh", "Ha Noi"],
        platforms=["vietnamworks", "itviec"],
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

    # 2. platforms=['all'] and platforms=['all', 'itviec'] omit source LIKE clause completely
    for all_plat in (["all"], ["ALL"], "all", ["all", "itviec"]):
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
        platforms=["vietnamworks", "itviec", "topcv"],
    )
    assert len(executed_queries) == 1
    sql_multi_plat, params_multi_plat = executed_queries[0]
    assert (
        "(source LIKE %(plat_pattern_0)s OR source LIKE %(plat_pattern_1)s OR source LIKE %(plat_pattern_2)s)"
        in sql_multi_plat
    )
    assert params_multi_plat["plat_pattern_0"] == "%vietnamworks%"
    assert params_multi_plat["plat_pattern_1"] == "%itviec%"
    assert params_multi_plat["plat_pattern_2"] == "%topcv%"

