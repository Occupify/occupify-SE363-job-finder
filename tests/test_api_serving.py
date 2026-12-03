import hashlib
import io
from datetime import datetime, timezone
import docx
import psycopg
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
import services.api_serving as api_mod
from services.api_serving import (
    app,
    parse_min_exp,
    compute_skills_match,
    compute_experience_match,
    compute_role_match,
    compute_final_score,
    compute_rule_score,
    JobSearchRequest,
)
from services.storage.cv_storage import CVFileStorage
from services.storage.pgvector_storage import CANONICAL_LOCATIONS, normalize_job_status


def test_parse_min_exp():
    assert parse_min_exp("3 năm") == 3.0
    assert parse_min_exp("2-3 years") == 2.0
    assert parse_min_exp("1 year") == 1.0
    assert parse_min_exp("Không yêu cầu") == 0.0
    assert parse_min_exp("") == 0.0


def test_compute_skills_match():
    # 2 out of 3 matched = 0.6667
    candidate_skills = ["Python", "Docker", "Go"]
    job_skills = "Python, FastAPI, Docker, Kubernetes"
    score = compute_skills_match(job_skills, candidate_skills)
    assert score == pytest.approx(0.6667, abs=1e-3)

    # 100% matched
    candidate_skills_all = ["Python", "FastAPI"]
    assert compute_skills_match(job_skills, candidate_skills_all) == 1.0

    # 0% matched
    candidate_skills_none = ["Ruby", "Rails"]
    assert compute_skills_match(job_skills, candidate_skills_none) == 0.0

    # Empty candidate skills defaults to 1.0
    assert compute_skills_match(job_skills, []) == 1.0


def test_compute_experience_match():
    # Candidate exceeds required exp -> 1.0
    assert compute_experience_match("2 năm", 3.0) == 1.0
    assert compute_experience_match("3 years", 3.0) == 1.0

    # Candidate has gap: 3 years required, 2 years candidate -> gap 1 year -> 0.75
    score_gap = compute_experience_match("3 năm", 2.0)
    assert score_gap == 0.75

    # No experience required -> 1.0
    assert compute_experience_match("Không yêu cầu", 1.0) == 1.0

    # Candidate experience not specified -> 1.0
    assert compute_experience_match("3 năm", None) == 1.0


def test_compute_role_match():
    # Direct match on role_category
    assert compute_role_match(job_role="ai", job_title="AI Engineer", candidate_role="ai") == 1.0
    assert compute_role_match(job_role="data", job_title="Data Analyst", candidate_role="data") == 1.0

    # Keyword match in job title
    assert compute_role_match(job_role=None, job_title="Senior Python Backend Developer", candidate_role="python") == 1.0

    # Mismatch role
    score_mismatch = compute_role_match(job_role="project", job_title="Scrum Master", candidate_role="ai")
    assert score_mismatch == 0.2


def test_compute_final_score_weights():
    # Final score directly evaluates cosine similarity between query and job embeddings
    assert compute_final_score(0.85) == 0.85
    assert compute_final_score(1.0) == 1.0
    assert compute_final_score(0.0) == 0.0
    assert compute_final_score(1.2) == 1.0  # Clamped to 1.0
    assert compute_final_score(-0.1) == 0.0  # Clamped to 0.0
    # Backward-compatible keyword arg
    assert compute_final_score(0.5, semantic_score=0.92) == 0.92


def test_metrics_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "system_performance" in data
    assert "ai_quality" in data
    assert data["ai_quality"]["metric"] == "cosine_similarity"
    assert data["ai_quality"]["vector_dimension"] == 1024


def test_search_endpoint_with_filters():
    try:
        from services.storage.pgvector_storage import PgVectorStorage
        storage = PgVectorStorage()
        if storage.count() == 0:
            pytest.skip("PostgreSQL empty or unavailable")
    except Exception as e:
        pytest.skip(f"PostgreSQL not available: {e}")

    with TestClient(app) as client:
        payload = {
            "user_id": "test_filter_user",
            "level": "Senior",
            "location": "Hồ Chí Minh",
            "skills": ["Python", "FastAPI"],
            "top_k": 3,
        }
        response = client.post("/api/v1/jobs/search", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["target_level"] == "Senior"
        assert "Hồ Chí Minh" in data["target_locations"]
        assert len(data["jobs"]) > 0
        first_job = data["jobs"][0]
        assert "similarity" in first_job
        assert "rank" in first_job
        assert "final_score" in first_job
        assert first_job["final_score"] == first_job["similarity"]


def _sample_candidates():
    return [
        {
            "id": "itviec:101",
            "source": "itviec",
            "url": "https://itviec.com/it-jobs/senior-python-backend-101",
            "title": "Senior Python Backend Engineer",
            "company_name": "Alpha Tech",
            "locations": "Hồ Chí Minh",
            "job_level": "Senior",
            "role_category": "software",
            "skills": "Python, FastAPI, PostgreSQL, Docker",
            "salary_raw": "35 - 50 triệu",
            "salary_min": 35000000.0,
            "salary_max": 50000000.0,
            "experience": "3 năm",
            "is_closed": 0,
            "expired_date": "2026-12-31",
            "similarity": 0.89,
        },
        {
            "id": "topdev:202",
            "source": "topdev",
            "url": "https://topdev.vn/detail-jobs/junior-data-analyst-202",
            "title": "Junior Data Analyst",
            "company_name": "Beta Data",
            "locations": "Hà Nội",
            "job_level": "Junior",
            "role_category": "data",
            "skills": "SQL, Excel, PowerBI",
            "salary_raw": "15 - 20 triệu",
            "salary_min": 15000000.0,
            "salary_max": 20000000.0,
            "experience": "1 year",
            "is_closed": 0,
            "expired_date": "2026-11-30",
            "similarity": 0.65,
        },
    ]


def _sample_mixed_candidates():
    return _sample_candidates() + [
        {
            "id": "topcv:303",
            "source": "topcv",
            "url": "https://www.topcv.vn/viec-lam/expired-python-dev/303.html",
            "title": "Expired Python Developer",
            "company_name": "Legacy Corp",
            "locations": "Hồ Chí Minh",
            "job_level": "Middle",
            "role_category": "software",
            "skills": "Python, Django",
            "salary_raw": "25 - 35 triệu",
            "salary_min": 25000000.0,
            "salary_max": 35000000.0,
            "experience": "2 năm",
            "is_closed": 1,
            "expired_date": "2025-01-15",
            "similarity": 0.92,
        }
    ]


class _FakeEmbedder:
    dim = 1024

    def embed_query(self, query: str):
        return [0.05] * 1024


class _FakeStorage:
    def __init__(self, rows=None, error=None, upsert_error=None, cv_save_error=None):
        self.rows = rows if rows is not None else _sample_candidates()
        self.error = error
        self.upsert_error = upsert_error
        self.cv_save_error = cv_save_error
        self.last_kwargs = None
        self.upserted_users = []
        self.saved_cvs = {}

    def count(self):
        return len(self.rows)

    def query_knn_cosine(self, **kwargs):
        self.last_kwargs = kwargs
        if self.error is not None:
            raise self.error
        status = normalize_job_status(kwargs.get("status", "RECRUITING"))
        filtered = []
        for row in self.rows:
            is_closed = int(row.get("is_closed", 0))
            if status == "RECRUITING" and is_closed != 0:
                continue
            if status == "EXPIRED" and is_closed != 1:
                continue
            filtered.append(dict(row))
        return filtered

    def upsert_user(self, user_id, email=None, role=None):
        if self.upsert_error is not None:
            raise self.upsert_error
        self.upserted_users.append({"user_id": user_id, "email": email, "role": role})
        return True

    def save_user_cv(self, cv_record):
        if self.cv_save_error is not None:
            raise self.cv_save_error
        record = dict(cv_record)
        record.setdefault("uploaded_at", "2026-12-03T10:00:00+00:00")
        self.saved_cvs[record["cv_id"]] = record
        return record["cv_id"]

    def list_user_cvs(self, user_id, limit=50):
        matches = [dict(r) for r in self.saved_cvs.values() if r.get("user_id") == user_id]
        matches.reverse()
        return matches[:limit]

    def get_user_cv(self, cv_id):
        rec = self.saved_cvs.get(cv_id)
        return dict(rec) if rec is not None else None

    def find_user_cv_by_sha256(self, user_id, sha256):
        matches = [
            dict(r)
            for r in self.saved_cvs.values()
            if r.get("user_id") == user_id and r.get("sha256") == sha256
        ]
        return matches[-1] if matches else None

    def count_user_cvs(self, user_id):
        return sum(1 for r in self.saved_cvs.values() if r.get("user_id") == user_id)


class _FakeRanker:
    def rank(self, candidate, jobs, top_k=None):
        ranked = []
        for idx, job in enumerate(reversed(jobs), start=1):
            item = dict(job)
            item["rank_score"] = round(1.5 - idx * 0.1, 4)
            item["final_rank"] = idx
            ranked.append(item)
        return ranked[:top_k] if top_k else ranked


def test_openapi_routes_only_expose_api_jobs(monkeypatch):
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    client = TestClient(app)
    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"].keys())
    assert "/api/jobs/cv-search" in paths
    assert "/api/jobs/search" in paths
    assert "/api/jobs/cvs" in paths
    assert "/api/jobs/cvs/{cv_id}" in paths
    assert "/api/v1/jobs/search" not in paths
    assert "/healthz" not in paths
    assert "/readyz" not in paths


def test_cv_search_txt_docx_and_xgb_reranking(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", _FakeRanker())

    client = TestClient(app)
    cv_text = (
        "Nguyen Van A - Senior Python Backend Engineer\n"
        "Location: Ho Chi Minh City\n"
        "Experience: 4 years experience building FastAPI, PostgreSQL, Docker, Kafka microservices.\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume.txt", cv_text, "text/plain")},
        data={
            "user_id": "cand-1",
            "location": "Hồ Chí Minh",
            "level": "Senior",
            "platform": "itviec",
            "top_k": "2",
            "strict_filters": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ranking_model"] == "xgb_ranker"
    assert body["status_filter"] == "RECRUITING"
    assert body["cv_id"] is not None
    assert "Python" in body["extracted_profile"]["skills"]
    assert body["extracted_profile"]["experience_years"] == 4.0
    assert body["target_platforms"] == ["itviec"]
    assert body["total_matches"] == 2
    assert body["jobs"][0]["rank_score"] is not None
    assert body["jobs"][0]["platform"] in ("itviec", "topdev")
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert fake_storage.last_kwargs["platforms"] == ["itviec"]
    assert fake_storage.last_kwargs["level"] == "Senior"
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh"]
    assert fake_storage.last_kwargs["status"] == "RECRUITING"

    # Test real .docx upload + cosine_fallback when ranker is None
    monkeypatch.setattr(api_mod, "ranker", None)
    doc = docx.Document()
    doc.add_paragraph("Senior Software Engineer - 5 years with Python, FastAPI, Redis in Hanoi")
    buf = io.BytesIO()
    doc.save(buf)
    resp_docx = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"top_k": "2"},
    )
    assert resp_docx.status_code == 200
    body_docx = resp_docx.json()
    assert body_docx["ranking_model"] == "cosine_fallback"
    assert body_docx["jobs"][0]["job_id"] == "itviec:101"


def test_cv_search_validation_413_415_422(monkeypatch, tmp_path):
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    client = TestClient(app)

    # 413: > 5 MB
    oversized = b"A" * (5 * 1024 * 1024 + 10)
    r413 = client.post("/api/jobs/cv-search", files={"file": ("big.txt", oversized, "text/plain")})
    assert r413.status_code == 413

    # 415: unsupported extension & fake PDF magic bytes
    r415_ext = client.post("/api/jobs/cv-search", files={"file": ("photo.png", b"\x89PNG\r\n", "image/png")})
    assert r415_ext.status_code == 415
    r415_magic = client.post("/api/jobs/cv-search", files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")})
    assert r415_magic.status_code == 415

    # 422: blank PDF (0 text extracted) & whitespace txt
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    r422_pdf = client.post("/api/jobs/cv-search", files={"file": ("blank.pdf", pdf_buf.getvalue(), "application/pdf")})
    assert r422_pdf.status_code == 422

    r422_ws = client.post("/api/jobs/cv-search", files={"file": ("empty.txt", b"   \n\t ", "text/plain")})
    assert r422_ws.status_code == 422
    assert list(tmp_path.rglob("*")) == []


def test_keyword_and_filter_search_post_and_get(monkeypatch):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "ranker", _FakeRanker())
    client = TestClient(app)

    # GET /api/jobs/search strictly filters on location, level, and platform enums
    resp_get = client.get(
        "/api/jobs/search",
        params=[
            ("q", "Python Backend"),
            ("location", "Hồ Chí Minh"),
            ("level", "Senior"),
            ("platforms", "itviec"),
            ("platforms", "vietnamworks"),
            ("strict_filters", "true"),
            ("top_k", "5"),
        ],
    )
    assert resp_get.status_code == 200
    data_get = resp_get.json()
    assert data_get["total_matches"] == 2
    assert data_get["target_locations"] == ["Hồ Chí Minh"]
    assert data_get["target_level"] == "Senior"
    assert data_get["target_platforms"] == ["itviec", "vietnamworks"]
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh"]
    assert fake_storage.last_kwargs["level"] == "Senior"
    assert fake_storage.last_kwargs["platforms"] == ["itviec", "vietnamworks"]
    assert fake_storage.last_kwargs["strict_filters"] is True

    # Invalid SQLi string in location enum is rejected at API boundary with 422
    resp_sqli_loc = client.post(
        "/api/jobs/search",
        json={"keyword": "Python", "location": "' OR 1=1 --", "platform": "topcv"},
    )
    assert resp_sqli_loc.status_code == 422

    # POST /api/jobs/search with platform, use_reranker=True, and SQLi keyword safety
    resp_post = client.post(
        "/api/jobs/search",
        json={
            "keyword": "Python'; DROP TABLE jobs; --",
            "location": "Hồ Chí Minh",
            "platform": "topcv",
            "use_reranker": True,
            "top_k": 2,
        },
    )
    assert resp_post.status_code == 200
    data_post = resp_post.json()
    assert data_post["ranking_model"] == "xgb_ranker"
    assert data_post["target_locations"] == ["Hồ Chí Minh"]
    assert data_post["target_platforms"] == ["topcv"]
    assert data_post["total_matches"] == 2

    # 503 when database fails
    monkeypatch.setattr(api_mod, "storage", _FakeStorage(error=psycopg.OperationalError("connection refused")))
    r503 = client.get("/api/jobs/search", params={"q": "Python"})
    assert r503.status_code == 503
    assert "connection refused" not in r503.json()["detail"]


def test_health_rule_score_fallback_and_uninitialized_guards(monkeypatch):
    client = TestClient(app)

    # 1. Health healthy vs degraded
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    monkeypatch.setattr(api_mod, "ranker", _FakeRanker())
    r_ok = client.get("/health")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "healthy"
    assert r_ok.json()["indexed_jobs"] == 2
    assert r_ok.json()["xgb_ranker_loaded"] is True

    class _BrokenCountStorage(_FakeStorage):
        def count(self):
            raise psycopg.OperationalError("db down")

    monkeypatch.setattr(api_mod, "storage", _BrokenCountStorage())
    r_deg = client.get("/health")
    assert r_deg.status_code == 200
    assert r_deg.json()["status"] == "degraded"
    assert r_deg.json()["indexed_jobs"] is None

    # 2. compute_rule_score helper
    req = JobSearchRequest(skills=["Python", "FastAPI"], experience_years=3.0, role="software")
    rule_sc = compute_rule_score(
        {"skills": "Python, FastAPI", "experience": "2 năm", "role_category": "software", "title": "Python Dev"},
        req,
    )
    assert rule_sc == pytest.approx(1.0, abs=1e-3)

    # 3. Ranker exception falls back gracefully to cosine_fallback
    class _BrokenRanker:
        def rank(self, candidate, jobs, top_k=None):
            raise RuntimeError("xgboost inference boom")

    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    monkeypatch.setattr(api_mod, "ranker", _BrokenRanker())
    r_fb = client.post("/api/jobs/search", json={"keyword": "Python", "use_reranker": True, "top_k": 2})
    assert r_fb.status_code == 200
    assert r_fb.json()["ranking_model"] == "cosine_fallback"

    # 4. Uninitialized services -> 503 on both endpoints
    monkeypatch.setattr(api_mod, "embedder", None)
    assert client.post("/api/jobs/search", json={"keyword": "Python"}).status_code == 503
    assert client.post("/api/jobs/cv-search", files={"file": ("cv.txt", b"Python developer", "text/plain")}).status_code == 503


# ---------------------------------------------------------------------------
# T1-06: Gateway Identity Headers & Auto-Upsert (Open / No Auth)
# ---------------------------------------------------------------------------


def test_gateway_headers_upsert_and_override_user_id(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    headers = {
        "X-User-Id": "usr-9001",
        "X-User-Email": "Dev.User@Gmail.com",
        "X-User-Role": "CANDIDATE",
    }

    # GET /api/jobs/search
    r_get = client.get("/api/jobs/search", params={"q": "Python", "user_id": "ignored-body"}, headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["user_id"] == "usr-9001"

    # POST /api/jobs/search
    r_post = client.post("/api/jobs/search", json={"keyword": "Python", "user_id": "ignored-body"}, headers=headers)
    assert r_post.status_code == 200
    assert r_post.json()["user_id"] == "usr-9001"

    # POST /api/jobs/cv-search
    cv_bytes = b"Senior Python Engineer with 5 years FastAPI PostgreSQL experience in Ho Chi Minh City"
    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume.txt", cv_bytes, "text/plain")},
        data={"user_id": "ignored-form"},
        headers=headers,
    )
    assert r_cv.status_code == 200
    assert r_cv.json()["user_id"] == "usr-9001"

    # POST /api/v1/jobs/search (legacy route)
    r_legacy = client.post("/api/v1/jobs/search", json={"keyword": "Python"}, headers=headers)
    assert r_legacy.status_code == 200
    assert r_legacy.json()["user_id"] == "usr-9001"

    assert len(fake_storage.upserted_users) == 4
    for entry in fake_storage.upserted_users:
        assert entry == {
            "user_id": "usr-9001",
            "email": "Dev.User@Gmail.com",
            "role": "CANDIDATE",
        }


def test_missing_gateway_headers_skips_upsert_and_defaults_to_guest(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    r_get = client.get("/api/jobs/search", params={"q": "Python"})
    assert r_get.status_code == 200
    assert r_get.json()["user_id"] == "guest"

    r_post = client.post("/api/jobs/search", json={"keyword": "Python"})
    assert r_post.status_code == 200
    assert r_post.json()["user_id"] == "guest"

    r_post_explicit = client.post("/api/jobs/search", json={"keyword": "Python", "user_id": "direct-u1"})
    assert r_post_explicit.status_code == 200
    assert r_post_explicit.json()["user_id"] == "direct-u1"

    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume.txt", b"Python FastAPI developer 3 years experience", "text/plain")},
    )
    assert r_cv.status_code == 200
    assert r_cv.json()["user_id"] == "guest"

    assert fake_storage.upserted_users == []


def test_gateway_email_only_header_upserts_normalized_email(monkeypatch):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    headers = {"X-User-Email": "  Alice.Dev@Gmail.COM  ", "X-User-Role": "CANDIDATE"}

    # Fallback is guest -> returns normalized email
    r1 = client.get("/api/jobs/search", params={"q": "Python"}, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["user_id"] == "alice.dev@gmail.com"

    # Explicit non-guest fallback -> keeps explicit user_id while still upserting normalized email
    r2 = client.post("/api/jobs/search", json={"keyword": "Python", "user_id": "custom-42"}, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["user_id"] == "custom-42"

    assert len(fake_storage.upserted_users) == 2
    assert fake_storage.upserted_users[0] == {
        "user_id": "alice.dev@gmail.com",
        "email": "alice.dev@gmail.com",
        "role": "CANDIDATE",
    }


def test_gateway_user_upsert_failure_is_fail_open(monkeypatch, tmp_path):
    fake_storage = _FakeStorage(upsert_error=RuntimeError("db lock timeout"))
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    headers = {"X-User-Id": "usr-failopen", "X-User-Email": "failopen@gmail.com"}

    r_get = client.get("/api/jobs/search", params={"q": "Python"}, headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["user_id"] == "usr-failopen"

    r_post = client.post("/api/jobs/search", json={"keyword": "Python"}, headers=headers)
    assert r_post.status_code == 200
    assert r_post.json()["user_id"] == "usr-failopen"

    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv.txt", b"Senior Python FastAPI Backend Developer", "text/plain")},
        headers=headers,
    )
    assert r_cv.status_code == 200
    assert r_cv.json()["user_id"] == "usr-failopen"


# ---------------------------------------------------------------------------
# T1-06: Job Status Filter (RECRUITING | EXPIRED | ALL) & JobMatchItem fields
# ---------------------------------------------------------------------------


def test_status_filter_recruiting_expired_all_and_match_item_fields(monkeypatch, tmp_path):
    fake_storage = _FakeStorage(rows=_sample_mixed_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    # Default GET -> RECRUITING only
    r_def = client.get("/api/jobs/search", params={"q": "Python"})
    assert r_def.status_code == 200
    body_def = r_def.json()
    assert body_def["status_filter"] == "RECRUITING"
    assert body_def["total_matches"] == 2
    assert all(j["is_closed"] is False and j["job_status"] == "RECRUITING" for j in body_def["jobs"])
    assert body_def["jobs"][0]["expired_date"] == "2026-12-31"
    assert fake_storage.last_kwargs["status"] == "RECRUITING"

    # Case-insensitive EXPIRED on POST
    r_exp = client.post("/api/jobs/search", json={"keyword": "Python", "status": "expired"})
    assert r_exp.status_code == 200
    body_exp = r_exp.json()
    assert body_exp["status_filter"] == "EXPIRED"
    assert body_exp["total_matches"] == 1
    assert body_exp["jobs"][0]["job_id"] == "topcv:303"
    assert body_exp["jobs"][0]["is_closed"] is True
    assert body_exp["jobs"][0]["job_status"] == "EXPIRED"
    assert body_exp["jobs"][0]["expired_date"] == "2025-01-15"
    assert fake_storage.last_kwargs["status"] == "EXPIRED"

    # ALL on GET
    r_all = client.get("/api/jobs/search", params={"q": "Python", "status": "all"})
    assert r_all.status_code == 200
    body_all = r_all.json()
    assert body_all["status_filter"] == "ALL"
    assert body_all["total_matches"] == 3
    statuses = {j["job_id"]: (j["is_closed"], j["job_status"]) for j in body_all["jobs"]}
    assert statuses["itviec:101"] == (False, "RECRUITING")
    assert statuses["topcv:303"] == (True, "EXPIRED")

    # EXPIRED on POST /api/jobs/cv-search
    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv.txt", b"Python developer 3 years Django FastAPI", "text/plain")},
        data={"status": "  expired  "},
    )
    assert r_cv.status_code == 200
    body_cv = r_cv.json()
    assert body_cv["status_filter"] == "EXPIRED"
    assert body_cv["total_matches"] == 1
    assert body_cv["jobs"][0]["job_status"] == "EXPIRED"
    assert fake_storage.last_kwargs["status"] == "EXPIRED"


def test_status_filter_invalid_returns_422(monkeypatch, tmp_path):
    fake_storage = _FakeStorage(rows=_sample_mixed_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(tmp_path))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    assert client.get("/api/jobs/search", params={"q": "Python", "status": "INVALID"}).status_code == 422
    assert client.post("/api/jobs/search", json={"keyword": "Python", "status": "OPEN"}).status_code == 422
    r_cv_bad = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv.txt", b"Python developer 3 years experience", "text/plain")},
        data={"status": "INVALID"},
    )
    assert r_cv_bad.status_code == 422
    assert list(tmp_path.rglob("*")) == []


# ---------------------------------------------------------------------------
# T1-07: Mounted Persistent CV Storage & Endpoints (/api/jobs/cvs)
# ---------------------------------------------------------------------------


def test_cv_persistence_list_and_download(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    cv_bytes = (
        "Nguyen Van A - Senior Python Backend Engineer\n"
        "Skills: Python, FastAPI, Docker, PostgreSQL\n"
        "Experience: 5 years building distributed backend systems in Ho Chi Minh City.\n"
    ).encode("utf-8")
    expected_sha = hashlib.sha256(cv_bytes).hexdigest()

    headers = {"X-User-Id": "usr-cv-1", "X-User-Email": "cv.user@gmail.com", "X-User-Role": "CANDIDATE"}
    r_upload = client.post(
        "/api/jobs/cv-search",
        files={"file": ("CV_Nguyễn.txt", cv_bytes, "text/plain")},
        headers=headers,
    )
    assert r_upload.status_code == 200
    upload_body = r_upload.json()
    cv_id = upload_body["cv_id"]
    assert cv_id is not None
    assert cv_id in fake_storage.saved_cvs

    # GET /api/jobs/cvs lists the uploaded CV for this user
    r_list = client.get("/api/jobs/cvs", headers=headers)
    assert r_list.status_code == 200
    list_body = r_list.json()
    assert list_body["user_id"] == "usr-cv-1"
    assert list_body["total"] == 1
    item = list_body["cvs"][0]
    assert item["cv_id"] == cv_id
    assert item["original_filename"] == "CV_Nguyễn.txt"
    assert item["sha256"] == expected_sha
    assert item["file_size"] == len(cv_bytes)
    assert "Python" in item["skills"]

    # GET /api/jobs/cvs?user_id=other returns empty list
    r_other = client.get("/api/jobs/cvs", params={"user_id": "other-user"})
    assert r_other.status_code == 200
    assert r_other.json()["total"] == 0
    assert r_other.json()["cvs"] == []

    # GET /api/jobs/cvs/{cv_id} returns exact bytes + safe Content-Disposition
    r_dl = client.get(f"/api/jobs/cvs/{cv_id}")
    assert r_dl.status_code == 200
    assert r_dl.content == cv_bytes
    assert r_dl.headers["content-type"].startswith("text/plain")
    disp = r_dl.headers["content-disposition"]
    assert disp.startswith('attachment; filename="')
    assert "UTF-8''" in disp

    # Unknown cv_id -> 404
    r_404 = client.get("/api/jobs/cvs/does-not-exist")
    assert r_404.status_code == 404


def test_cv_download_missing_file_404_path_traversal_400_and_header_sanitization(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    client = TestClient(app)

    # Record pointing to missing file -> 404
    fake_storage.saved_cvs["missing-file"] = {
        "cv_id": "missing-file",
        "user_id": "u1",
        "original_filename": "gone.txt",
        "stored_path": "u1/nonexistent.txt",
        "content_type": "text/plain",
        "file_size": 10,
        "sha256": "0" * 64,
    }
    assert client.get("/api/jobs/cvs/missing-file").status_code == 404

    # Record with path traversal in stored_path -> 400
    fake_storage.saved_cvs["evil-path"] = {
        "cv_id": "evil-path",
        "user_id": "u1",
        "original_filename": "passwd.txt",
        "stored_path": "../../etc/passwd",
        "content_type": "text/plain",
        "file_size": 10,
        "sha256": "0" * 64,
    }
    assert client.get("/api/jobs/cvs/evil-path").status_code == 400

    # Record with header-injection characters in original_filename -> sanitized Content-Disposition
    saved = cv_store.save_cv(b"hello cv content", "u1", "safe.txt", "text/plain")
    fake_storage.saved_cvs[saved["cv_id"]] = {
        **saved,
        "original_filename": 'evil"\r\nX-Injected: yes/../../report.txt',
    }
    r_san = client.get(f"/api/jobs/cvs/{saved['cv_id']}")
    assert r_san.status_code == 200
    assert r_san.content == b"hello cv content"
    disp = r_san.headers["content-disposition"]
    assert "\r" not in disp and "\n" not in disp
    assert "X-Injected" not in disp
    assert disp == 'attachment; filename="report.txt"'


def test_cv_persistence_failure_is_fail_open_and_cleans_orphan(monkeypatch, tmp_path):
    fake_storage = _FakeStorage(cv_save_error=RuntimeError("db write failed"))
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    r = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv.txt", b"Senior Python Backend Engineer with FastAPI and Docker", "text/plain")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["cv_id"] is None
    assert body["total_matches"] == 2
    # Orphaned file should have been cleaned up after DB metadata failure
    saved_files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert saved_files == []


def test_cv_endpoints_postgres_row_shapes_unicode_filename_and_503_guards(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    client = TestClient(app)

    # Simulate real PostgreSQL row shape: comma-separated skills string + datetime uploaded_at
    # and pure non-ASCII stem filename
    saved = cv_store.save_cv(b"unicode cv bytes", "u-pg", "Đỗ.txt", "text/plain")
    fake_storage.saved_cvs[saved["cv_id"]] = {
        **saved,
        "original_filename": "Đỗ.txt",
        "skills": "Python, PostgreSQL, Docker",
        "uploaded_at": datetime(2026, 12, 3, 10, 30, 0, tzinfo=timezone.utc),
    }

    r_list = client.get("/api/jobs/cvs", params={"user_id": "u-pg"})
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["total"] == 1
    assert body["cvs"][0]["skills"] == ["Python", "PostgreSQL", "Docker"]
    assert body["cvs"][0]["uploaded_at"] == "2026-12-03T10:30:00+00:00"

    r_dl = client.get(f"/api/jobs/cvs/{saved['cv_id']}")
    assert r_dl.status_code == 200
    assert r_dl.content == b"unicode cv bytes"
    assert r_dl.headers["content-disposition"].startswith('attachment; filename="cv.txt"; filename*=UTF-8\'\'')

    # Email-only gateway header fail-open
    monkeypatch.setattr(api_mod, "storage", _FakeStorage(upsert_error=RuntimeError("upsert boom")))
    r_em = client.get("/api/jobs/search", params={"q": "Python"}, headers={"X-User-Email": "fail@gmail.com"})
    assert r_em.status_code == 200
    assert r_em.json()["user_id"] == "fail@gmail.com"

    # Storage DB failure -> 503 on /api/jobs/cvs and /api/jobs/cvs/{cv_id}
    class _BrokenCVStorage(_FakeStorage):
        def list_user_cvs(self, user_id, limit=50):
            raise psycopg.OperationalError("pg down")

        def get_user_cv(self, cv_id):
            raise psycopg.OperationalError("pg down")

    monkeypatch.setattr(api_mod, "storage", _BrokenCVStorage())
    assert client.get("/api/jobs/cvs").status_code == 503
    assert client.get("/api/jobs/cvs/some-id").status_code == 503

    # Uninitialized storage -> 503 on /api/jobs/cvs and /api/jobs/cvs/{cv_id}
    monkeypatch.setattr(api_mod, "storage", None)
    assert client.get("/api/jobs/cvs").status_code == 503
    assert client.get("/api/jobs/cvs/some-id").status_code == 503


def test_cv_download_safe_media_type_nosniff_and_control_char_stripping(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    # Upload .txt CV with attacker-spoofed Content-Type: text/html and control chars in filename
    cv_bytes = b"Senior Python Developer\nSkills: Python, FastAPI, Docker\n"
    r_up = client.post(
        "/api/jobs/cv-search",
        files={"file": ("re\x07su\x1bme\x7f.txt", cv_bytes, "text/html")},
        headers={"X-User-Id": "usr-xss"},
    )
    assert r_up.status_code == 200
    cv_id = r_up.json()["cv_id"]
    assert cv_id is not None

    # Also test a stored record with control chars in original_filename directly
    fake_storage.saved_cvs[cv_id]["original_filename"] = "cv\x01\x07\x1b\x7f_report.txt"
    fake_storage.saved_cvs[cv_id]["content_type"] = "text/html"

    r_dl = client.get(f"/api/jobs/cvs/{cv_id}", headers={"X-User-Id": "usr-xss"})
    assert r_dl.status_code == 200
    assert r_dl.content == cv_bytes
    assert r_dl.headers["content-type"] == "text/plain; charset=utf-8"
    assert r_dl.headers["x-content-type-options"] == "nosniff"
    disp = r_dl.headers["content-disposition"]
    assert disp == 'attachment; filename="cv_report.txt"'
    assert all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in disp)


def test_cv_deduplication_and_quotas_fail_open(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path, max_per_user=1, max_total_bytes=10_000)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    headers = {"X-User-Id": "usr-quota"}
    cv_v1 = b"Senior Python Engineer - FastAPI, PostgreSQL, Docker, 5 years experience"

    # 1. First upload persists 1 file and 1 DB row
    r1 = client.post("/api/jobs/cv-search", files={"file": ("cv1.txt", cv_v1, "text/plain")}, headers=headers)
    assert r1.status_code == 200
    cv_id_1 = r1.json()["cv_id"]
    assert cv_id_1 is not None

    # 2. Exact duplicate upload reuses same cv_id without writing a second file or row
    r2 = client.post("/api/jobs/cv-search", files={"file": ("cv1_copy.txt", cv_v1, "text/plain")}, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["cv_id"] == cv_id_1
    assert len(fake_storage.saved_cvs) == 1
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 1

    # 3. Second distinct CV exceeds max_per_user=1 -> fails open (HTTP 200, cv_id=None)
    cv_v2 = b"Staff Go Backend Engineer - Kubernetes, gRPC, Kafka, 7 years experience"
    r3 = client.post("/api/jobs/cv-search", files={"file": ("cv2.txt", cv_v2, "text/plain")}, headers=headers)
    assert r3.status_code == 200
    assert r3.json()["cv_id"] is None
    assert r3.json()["total_matches"] == 2
    assert len(fake_storage.saved_cvs) == 1
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 1

    # 4. Total bytes quota exceeded -> fails open (HTTP 200, cv_id=None)
    tiny_store = CVFileStorage(tmp_path / "tiny", max_per_user=20, max_total_bytes=20)
    monkeypatch.setattr(api_mod, "cv_storage", tiny_store)
    r4 = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv_big.txt", cv_v2, "text/plain")},
        headers={"X-User-Id": "usr-tiny"},
    )
    assert r4.status_code == 200
    assert r4.json()["cv_id"] is None
    assert [p for p in (tmp_path / "tiny").rglob("*") if p.is_file()] == []


def test_cv_download_cross_user_idor_guard(monkeypatch, tmp_path):
    fake_storage = _FakeStorage()
    cv_store = CVFileStorage(tmp_path)
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", cv_store)
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    cv_bytes = b"Alice Resume - Python Backend Engineer 4 years experience"
    r_up = client.post(
        "/api/jobs/cv-search",
        files={"file": ("alice.txt", cv_bytes, "text/plain")},
        headers={"X-User-Id": "user-A", "X-User-Role": "CANDIDATE"},
    )
    assert r_up.status_code == 200
    cv_id = r_up.json()["cv_id"]
    assert cv_id is not None

    # User B (non-ADMIN) via gateway cannot download User A's CV -> 404
    r_idor = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={"X-User-Id": "user-B", "X-User-Role": "CANDIDATE"},
    )
    assert r_idor.status_code == 404

    # Email-only gateway identity for another user -> 404
    r_idor_email = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={"X-User-Email": "other@gmail.com"},
    )
    assert r_idor_email.status_code == 404

    # User A (owner) -> 200
    r_owner = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={"X-User-Id": "user-A", "X-User-Role": "CANDIDATE"},
    )
    assert r_owner.status_code == 200
    assert r_owner.content == cv_bytes

    # ADMIN role -> 200
    r_admin = client.get(
        f"/api/jobs/cvs/{cv_id}",
        headers={"X-User-Id": "admin-1", "X-User-Role": "ADMIN"},
    )
    assert r_admin.status_code == 200
    assert r_admin.content == cv_bytes

    # Headerless direct/local call -> 200
    r_direct = client.get(f"/api/jobs/cvs/{cv_id}")
    assert r_direct.status_code == 200
    assert r_direct.content == cv_bytes


def test_job_match_item_includes_url_across_search_and_cv_search(monkeypatch, tmp_path):
    fake_storage = _FakeStorage(_sample_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "ranker", None)
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))

    client = TestClient(app)

    r_get = client.get("/api/jobs/search", params={"q": "Python"})
    assert r_get.status_code == 200
    assert r_get.json()["jobs"][0]["url"] == "https://itviec.com/it-jobs/senior-python-backend-101"

    r_post = client.post("/api/jobs/search", json={"keyword": "Python"})
    assert r_post.status_code == 200
    assert r_post.json()["jobs"][0]["url"] == "https://itviec.com/it-jobs/senior-python-backend-101"

    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume.txt", b"Senior Python FastAPI PostgreSQL Developer 4 years", "text/plain")},
    )
    assert r_cv.status_code == 200
    assert r_cv.json()["jobs"][0]["url"] == "https://itviec.com/it-jobs/senior-python-backend-101"


def test_enum_filters_openapi_dropdowns_empty_form_and_filters_endpoint(monkeypatch, tmp_path):
    """Verify Swagger OpenAPI exposes pure array-of-$ref enums (no anyOf wrapper) and empty strings map cleanly."""
    app.openapi_schema = None
    schema = app.openapi()
    comps = schema["components"]["schemas"]

    # All 4 filter enums exist in OpenAPI components
    for enum_name in ("JobLocationFilter", "JobLevelFilter", "JobPlatformFilter", "JobStatusFilter"):
        assert enum_name in comps
        assert "enum" in comps[enum_name]

    # /api/jobs/cv-search form fields use direct array-of-$ref for multi-choice dropdowns, and single $ref for status
    cv_ref = schema["paths"]["/api/jobs/cv-search"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
    cv_props = comps[cv_ref.split("/")[-1]]["properties"]
    for field_name, enum_name in (
        ("location", "JobLocationFilter"),
        ("level", "JobLevelFilter"),
        ("platform", "JobPlatformFilter"),
    ):
        assert "anyOf" not in cv_props[field_name]
        assert cv_props[field_name]["type"] == "array"
        assert cv_props[field_name]["items"] == {"$ref": f"#/components/schemas/{enum_name}"}
    assert "anyOf" not in cv_props["status"]
    assert cv_props["status"]["$ref"] == "#/components/schemas/JobStatusFilter"

    # GET /api/jobs/search query params also expose direct array-of-$ref for multi-choice filters and single $ref for status
    get_params = {p["name"]: p["schema"] for p in schema["paths"]["/api/jobs/search"]["get"]["parameters"]}
    for field_name, enum_name in (
        ("location", "JobLocationFilter"),
        ("level", "JobLevelFilter"),
        ("platform", "JobPlatformFilter"),
    ):
        assert "anyOf" not in get_params[field_name]
        assert get_params[field_name]["type"] == "array"
        assert get_params[field_name]["items"] == {"$ref": f"#/components/schemas/{enum_name}"}
    assert "anyOf" not in get_params["status"]
    assert get_params["status"]["$ref"] == "#/components/schemas/JobStatusFilter"

    # Empty strings in multipart form (Swagger "Send empty value") map cleanly to None
    fake_storage = _FakeStorage(_sample_candidates())
    fake_storage.get_filter_options = lambda status="RECRUITING": {
        "status_filter": status,
        "statuses": {"RECRUITING": 2, "EXPIRED": 1, "ALL": 3},
        "platforms": [{"value": "vietnamworks", "count": 2}],
        "levels": [{"value": "Senior", "count": 1}],
        "locations": [{"value": "Hồ Chí Minh", "count": 1}],
    }
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "ranker", None)
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))

    client = TestClient(app)
    r_empty = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume.txt", b"Senior Python FastAPI Developer 4 years", "text/plain")},
        data={"location": "", "level": "", "platform": "", "status": "RECRUITING"},
    )
    assert r_empty.status_code == 200
    assert fake_storage.last_kwargs["platforms"] is None

    # Invalid enum values return 422
    r_bad = client.get("/api/jobs/search", params={"q": "Python", "platform": "unknown_site"})
    assert r_bad.status_code == 422

    # GET /api/jobs/filters returns live DB counts
    r_filters = client.get("/api/jobs/filters", params={"status": "RECRUITING"})
    assert r_filters.status_code == 200
    f_body = r_filters.json()
    assert f_body["statuses"]["RECRUITING"] == 2
    assert f_body["platforms"][0]["value"] == "vietnamworks"


def test_multi_choice_enum_filters_get_post_cv_search_and_invalid_422(monkeypatch, tmp_path):
    """Verify multi-choice location/level/platform filters across GET, POST JSON, and multipart cv-search."""
    fake_storage = _FakeStorage(_sample_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))
    monkeypatch.setattr(api_mod, "ranker", None)

    client = TestClient(app)

    # 1. GET /api/jobs/search with repeated query params
    r_get_rep = client.get(
        "/api/jobs/search",
        params=[
            ("q", "Python Backend"),
            ("location", "Hồ Chí Minh"),
            ("location", "Hà Nội"),
            ("level", "Middle"),
            ("level", "Senior"),
            ("platform", "vietnamworks"),
            ("platform", "itviec"),
            ("status", "RECRUITING"),
            ("strict_filters", "true"),
            ("top_k", "5"),
        ],
    )
    assert r_get_rep.status_code == 200
    b_rep = r_get_rep.json()
    assert b_rep["target_locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert b_rep["target_levels"] == ["Middle", "Senior"]
    assert b_rep["target_level"] == "Middle, Senior"
    assert b_rep["target_platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert fake_storage.last_kwargs["level"] == ["Middle", "Senior"]
    assert fake_storage.last_kwargs["platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["strict_filters"] is True

    # 2. GET /api/jobs/search with comma-separated query strings (exact canonical enum values)
    r_get_csv = client.get(
        "/api/jobs/search",
        params={
            "q": "Python Backend",
            "location": "Đà Nẵng, Remote",
            "level": "Middle, Senior",
            "platform": "vietnamworks, itviec",
            "strict_filters": "true",
        },
    )
    assert r_get_csv.status_code == 200
    b_csv = r_get_csv.json()
    assert b_csv["target_locations"] == ["Đà Nẵng", "Remote"]
    assert b_csv["target_levels"] == ["Middle", "Senior"]
    assert b_csv["target_platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["locations"] == ["Đà Nẵng", "Remote"]
    assert fake_storage.last_kwargs["level"] == ["Middle", "Senior"]
    assert fake_storage.last_kwargs["platforms"] == ["vietnamworks", "itviec"]

    # 3. POST /api/jobs/search JSON with locations/levels/platforms arrays
    r_post = client.post(
        "/api/jobs/search",
        json={
            "keyword": "Python Backend",
            "locations": ["Hồ Chí Minh", "Hà Nội"],
            "levels": ["Middle", "Senior"],
            "platforms": ["vietnamworks", "itviec"],
            "status": "RECRUITING",
            "strict_filters": True,
            "top_k": 5,
        },
    )
    assert r_post.status_code == 200
    b_post = r_post.json()
    assert b_post["target_locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert b_post["target_levels"] == ["Middle", "Senior"]
    assert b_post["target_level"] == "Middle, Senior"
    assert b_post["target_platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert fake_storage.last_kwargs["level"] == ["Middle", "Senior"]
    assert fake_storage.last_kwargs["platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["strict_filters"] is True

    # 4. POST /api/jobs/cv-search with repeated multipart form fields
    cv_bytes = b"Backend Engineer with Python, FastAPI, PostgreSQL, Docker experience."
    r_cv_rep = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume_rep.txt", cv_bytes, "text/plain")},
        data={
            "location": ["Hồ Chí Minh", "Hà Nội"],
            "level": ["Middle", "Senior"],
            "platform": ["vietnamworks", "itviec"],
            "status": "RECRUITING",
            "strict_filters": "true",
        },
    )
    assert r_cv_rep.status_code == 200
    b_cv_rep = r_cv_rep.json()
    assert b_cv_rep["target_locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert b_cv_rep["target_levels"] == ["Middle", "Senior"]
    assert b_cv_rep["target_level"] == "Middle, Senior"
    assert b_cv_rep["target_platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert fake_storage.last_kwargs["level"] == ["Middle", "Senior"]
    assert fake_storage.last_kwargs["platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["strict_filters"] is True

    # 5. POST /api/jobs/cv-search with comma-separated form strings
    r_cv_csv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume_csv.txt", cv_bytes, "text/plain")},
        data={
            "location": "Hồ Chí Minh, Hà Nội",
            "level": "Middle, Senior",
            "platform": "vietnamworks, itviec",
        },
    )
    assert r_cv_csv.status_code == 200
    b_cv_csv = r_cv_csv.json()
    assert b_cv_csv["target_locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert b_cv_csv["target_levels"] == ["Middle", "Senior"]
    assert b_cv_csv["target_platforms"] == ["vietnamworks", "itviec"]
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh", "Hà Nội"]
    assert fake_storage.last_kwargs["level"] == ["Middle", "Senior"]
    assert fake_storage.last_kwargs["platforms"] == ["vietnamworks", "itviec"]

    # 6. POST /api/jobs/cv-search with empty strings -> coerced to None (no explicit overrides; falls back to CV profile)
    r_cv_empty = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume_empty.txt", b"Python FastAPI developer building APIs", "text/plain")},
        data={"location": "", "level": "", "platform": ""},
    )
    assert r_cv_empty.status_code == 200
    b_cv_empty = r_cv_empty.json()
    assert fake_storage.last_kwargs["locations"] is None
    assert fake_storage.last_kwargs["platforms"] is None
    assert fake_storage.last_kwargs["level"] == b_cv_empty["extracted_profile"]["inferred_level"]

    # 6b. GET /api/jobs/search with empty strings -> coerced to None cleanly
    r_get_empty = client.get(
        "/api/jobs/search",
        params={"q": "Python", "location": "", "level": "", "platform": ""},
    )
    assert r_get_empty.status_code == 200
    assert fake_storage.last_kwargs["locations"] is None
    assert fake_storage.last_kwargs["level"] is None
    assert fake_storage.last_kwargs["platforms"] is None

    # 7. Invalid item inside a multi-choice list -> HTTP 422 across POST JSON, GET, and cv-search
    r_bad_post = client.post(
        "/api/jobs/search",
        json={"keyword": "Python", "levels": ["Senior", "InvalidLevel"]},
    )
    assert r_bad_post.status_code == 422

    r_bad_get_rep = client.get(
        "/api/jobs/search",
        params=[("q", "Python"), ("level", "Senior"), ("level", "InvalidLevel")],
    )
    assert r_bad_get_rep.status_code == 422

    r_bad_get_csv = client.get(
        "/api/jobs/search",
        params={"q": "Python", "level": "Senior,InvalidLevel"},
    )
    assert r_bad_get_csv.status_code == 422

    r_bad_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("resume_bad.txt", cv_bytes, "text/plain")},
        data={"level": ["Senior", "InvalidLevel"]},
    )
    assert r_bad_cv.status_code == 422

    # 8. Synonyms like 'HCMC' / 'Saigon' are strictly rejected (no synonym mapping)
    assert client.get("/api/jobs/search", params={"q": "Python", "location": "HCMC"}).status_code == 422
    assert client.post("/api/jobs/search", json={"keyword": "Python", "locations": ["Saigon"]}).status_code == 422


# ---------------------------------------------------------------------------
# F-T1-02..05: Deduplicated Locations, "all"/Multi Platform, Strict Filters Default
# ---------------------------------------------------------------------------


class _StrictFilteringFakeStorage(_FakeStorage):
    """Mirrors PgVectorStorage.query_knn_cosine strict vs backfill semantics for Tier 1 API tests."""

    def query_knn_cosine(self, **kwargs):
        self.last_kwargs = kwargs
        if self.error is not None:
            raise self.error
        status = normalize_job_status(kwargs.get("status", "RECRUITING"))
        top_k = int(kwargs.get("top_k", 10))
        strict_filters = bool(kwargs.get("strict_filters", True))

        level = kwargs.get("level")
        level_list = [level] if isinstance(level, str) else list(level or [])
        locations = kwargs.get("locations")
        loc_list = [locations] if isinstance(locations, str) else list(locations or [])
        platforms = kwargs.get("platforms")
        plat_list = [platforms] if isinstance(platforms, str) else list(platforms or [])
        if any(str(p).lower() == "all" for p in plat_list):
            plat_list = []

        status_rows = []
        for row in self.rows:
            is_closed = int(row.get("is_closed", 0))
            if status == "RECRUITING" and is_closed != 0:
                continue
            if status == "EXPIRED" and is_closed != 1:
                continue
            status_rows.append(dict(row))

        matched = []
        for row in status_rows:
            if level_list and not any(lv in (row.get("job_level") or "") for lv in level_list):
                continue
            if loc_list and not any(loc in (row.get("locations") or "") for loc in loc_list):
                continue
            if plat_list and not any(pl in (row.get("source") or "") for pl in plat_list):
                continue
            matched.append(row)

        if not strict_filters and len(matched) < top_k and (level_list or loc_list or plat_list):
            existing = {r["id"] for r in matched}
            for row in status_rows:
                if row["id"] not in existing:
                    matched.append(row)
                    existing.add(row["id"])
                    if len(matched) >= top_k:
                        break

        return matched[:top_k]


def _entry_and_senior_candidates():
    return [
        {
            "id": "vietnamworks:entry-1",
            "source": "vietnamworks",
            "url": "https://www.vietnamworks.com/entry-python-1",
            "title": "Entry Python Developer",
            "company_name": "Starter Labs",
            "locations": "Hồ Chí Minh",
            "job_level": "Entry",
            "role_category": "software",
            "skills": "Python, FastAPI",
            "salary_raw": "12 - 15 triệu",
            "salary_min": 12000000.0,
            "salary_max": 15000000.0,
            "experience": "0 năm",
            "is_closed": 0,
            "expired_date": "2026-12-31",
            "similarity": 0.78,
        },
        {
            "id": "itviec:senior-1",
            "source": "itviec",
            "url": "https://itviec.com/it-jobs/senior-python-1",
            "title": "Senior Python Architect",
            "company_name": "Enterprise Co",
            "locations": "Hồ Chí Minh",
            "job_level": "Senior",
            "role_category": "software",
            "skills": "Python, FastAPI, Docker, Kafka",
            "salary_raw": "50 - 70 triệu",
            "salary_min": 50000000.0,
            "salary_max": 70000000.0,
            "experience": "5 năm",
            "is_closed": 0,
            "expired_date": "2026-12-31",
            "similarity": 0.95,
        },
        {
            "id": "topcv:senior-2",
            "source": "topcv",
            "url": "https://www.topcv.vn/viec-lam/senior-backend-2",
            "title": "Senior Backend Engineer",
            "company_name": "Scale Corp",
            "locations": "Hà Nội",
            "job_level": "Senior",
            "role_category": "software",
            "skills": "Python, PostgreSQL",
            "salary_raw": "45 - 60 triệu",
            "salary_min": 45000000.0,
            "salary_max": 60000000.0,
            "experience": "4 năm",
            "is_closed": 0,
            "expired_date": "2026-12-31",
            "similarity": 0.91,
        },
        {
            "id": "topdev:middle-1",
            "source": "topdev",
            "url": "https://topdev.vn/detail-jobs/middle-backend-1",
            "title": "Middle Python Engineer",
            "company_name": "Mid Tech",
            "locations": "Đà Nẵng",
            "job_level": "Middle",
            "role_category": "software",
            "skills": "Python, Django",
            "salary_raw": "25 - 35 triệu",
            "salary_min": 25000000.0,
            "salary_max": 35000000.0,
            "experience": "2 năm",
            "is_closed": 0,
            "expired_date": "2026-12-31",
            "similarity": 0.84,
        },
    ]


def test_location_filter_deduplicated_exact_nine_and_ascii_rejected_422(monkeypatch, tmp_path):
    """F-T1-02: JobLocationFilter has exact 9 canonical Vietnamese/Remote values and rejects ASCII duplicates."""
    values = [member.value for member in api_mod.JobLocationFilter]
    assert len(values) == 9
    assert len(set(values)) == 9
    assert values == list(CANONICAL_LOCATIONS)
    for forbidden in ("Ho Chi Minh", "Ha Noi", "Da Nang"):
        assert forbidden not in values

    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)

    cv_bytes = b"Python Backend Developer 2 years experience"
    for bad_loc in ("Ho Chi Minh", "Ha Noi", "Da Nang"):
        assert client.get("/api/jobs/search", params={"q": "Python", "location": bad_loc}).status_code == 422
        assert client.post("/api/jobs/search", json={"keyword": "Python", "location": bad_loc}).status_code == 422
        assert client.post("/api/jobs/search", json={"keyword": "Python", "locations": [bad_loc]}).status_code == 422
        assert (
            client.post(
                "/api/jobs/cv-search",
                files={"file": ("cv.txt", cv_bytes, "text/plain")},
                data={"location": bad_loc},
            ).status_code
            == 422
        )


def test_platform_filter_all_and_multi_platform_across_endpoints(monkeypatch, tmp_path):
    """F-T1-03: JobPlatformFilter has 14 values with 'all' first; 'all' clears SQL platform restriction."""
    platform_values = [member.value for member in api_mod.JobPlatformFilter]
    assert len(platform_values) == 14
    assert platform_values[0] == "all"
    assert set(platform_values[1:]) == {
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
    }

    fake_storage = _StrictFilteringFakeStorage(rows=_entry_and_senior_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))
    monkeypatch.setattr(api_mod, "ranker", None)
    client = TestClient(app)
    cv_bytes = b"Python FastAPI PostgreSQL Developer building backend services."

    # 1. Omitted platform -> storage gets None, target_platforms == []
    r_omit = client.get("/api/jobs/search", params={"q": "Python"})
    assert r_omit.status_code == 200
    assert r_omit.json()["target_platforms"] == []
    assert fake_storage.last_kwargs["platforms"] is None

    # 2. platform=["all"] alone -> storage gets None, target_platforms == ["all"], returns all 4 platforms
    r_get_all = client.get("/api/jobs/search", params=[("q", "Python"), ("platform", "all")])
    assert r_get_all.status_code == 200
    assert r_get_all.json()["target_platforms"] == ["all"]
    assert r_get_all.json()["total_matches"] == 4
    assert fake_storage.last_kwargs["platforms"] is None

    r_post_all = client.post("/api/jobs/search", json={"keyword": "Python", "platforms": ["ALL"]})
    assert r_post_all.status_code == 200
    assert r_post_all.json()["target_platforms"] == ["all"]
    assert r_post_all.json()["total_matches"] == 4
    assert fake_storage.last_kwargs["platforms"] is None

    r_cv_all = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv_all.txt", cv_bytes, "text/plain")},
        data={"platform": "all"},
    )
    assert r_cv_all.status_code == 200
    assert r_cv_all.json()["target_platforms"] == ["all"]
    assert fake_storage.last_kwargs["platforms"] is None

    # 3. platform=["all", "itviec"] combined -> storage gets None, target_platforms == ["all"]
    r_get_combo = client.get("/api/jobs/search", params=[("q", "Python"), ("platform", "all"), ("platform", "itviec")])
    assert r_get_combo.status_code == 200
    assert r_get_combo.json()["target_platforms"] == ["all"]
    assert r_get_combo.json()["total_matches"] == 4
    assert fake_storage.last_kwargs["platforms"] is None

    r_post_combo = client.post("/api/jobs/search", json={"keyword": "Python", "platforms": ["all", "itviec"]})
    assert r_post_combo.status_code == 200
    assert r_post_combo.json()["target_platforms"] == ["all"]
    assert fake_storage.last_kwargs["platforms"] is None

    r_cv_combo = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv_combo.txt", cv_bytes, "text/plain")},
        data={"platform": ["all", "itviec"]},
    )
    assert r_cv_combo.status_code == 200
    assert r_cv_combo.json()["target_platforms"] == ["all"]
    assert fake_storage.last_kwargs["platforms"] is None

    # 4. Multi-platform ["vietnamworks", "itviec", "topcv"] -> passes all 3, excludes topdev
    three_platforms = ["vietnamworks", "itviec", "topcv"]

    r_get_3 = client.get(
        "/api/jobs/search",
        params=[("q", "Python")] + [("platform", p) for p in three_platforms],
    )
    assert r_get_3.status_code == 200
    b_get_3 = r_get_3.json()
    assert b_get_3["target_platforms"] == three_platforms
    assert fake_storage.last_kwargs["platforms"] == three_platforms
    assert {j["platform"] for j in b_get_3["jobs"]} == set(three_platforms)

    r_post_3 = client.post("/api/jobs/search", json={"keyword": "Python", "platforms": three_platforms})
    assert r_post_3.status_code == 200
    b_post_3 = r_post_3.json()
    assert b_post_3["target_platforms"] == three_platforms
    assert fake_storage.last_kwargs["platforms"] == three_platforms
    assert {j["platform"] for j in b_post_3["jobs"]} == set(three_platforms)

    r_cv_3 = client.post(
        "/api/jobs/cv-search",
        files={"file": ("cv_3.txt", cv_bytes, "text/plain")},
        data={"platform": three_platforms},
    )
    assert r_cv_3.status_code == 200
    b_cv_3 = r_cv_3.json()
    assert b_cv_3["target_platforms"] == three_platforms
    assert fake_storage.last_kwargs["platforms"] == three_platforms
    assert {j["platform"] for j in b_cv_3["jobs"]}.issubset(set(three_platforms))


def test_strict_filters_default_true_entry_never_leaks_senior_and_opt_in_false(monkeypatch, tmp_path):
    """F-T1-04: strict_filters defaults to True everywhere; level=Entry returns ONLY Entry (0 Senior)."""
    assert JobSearchRequest().strict_filters is True

    fake_storage = _StrictFilteringFakeStorage(rows=_entry_and_senior_candidates())
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
    monkeypatch.setattr(api_mod, "cv_storage", CVFileStorage(base_dir=tmp_path / "cvs"))
    monkeypatch.setattr(api_mod, "ranker", _FakeRanker())
    client = TestClient(app)

    # 1. GET /api/jobs/search default strict_filters=True
    r_get = client.get("/api/jobs/search", params={"q": "Python", "level": "Entry", "top_k": "10"})
    assert r_get.status_code == 200
    b_get = r_get.json()
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert b_get["total_matches"] == 1
    assert [j["job_level"] for j in b_get["jobs"]] == ["Entry"]

    # 2. POST /api/jobs/search default strict_filters=True (even with XGBRanker enabled)
    r_post = client.post(
        "/api/jobs/search",
        json={"keyword": "Python", "levels": ["Entry"], "use_reranker": True, "top_k": 10},
    )
    assert r_post.status_code == 200
    b_post = r_post.json()
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert b_post["total_matches"] == 1
    assert [j["job_level"] for j in b_post["jobs"]] == ["Entry"]

    # 3. POST /api/jobs/cv-search default strict_filters=True (with XGBRanker enabled)
    cv_bytes = b"Recent CS graduate seeking Python FastAPI developer role."
    r_cv = client.post(
        "/api/jobs/cv-search",
        files={"file": ("entry_cv.txt", cv_bytes, "text/plain")},
        data={"level": "Entry", "top_k": "10"},
    )
    assert r_cv.status_code == 200
    b_cv = r_cv.json()
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert b_cv["total_matches"] == 1
    assert [j["job_level"] for j in b_cv["jobs"]] == ["Entry"]

    # 4. Explicit strict_filters=False opt-in still works across all 3 endpoints
    r_get_relaxed = client.get(
        "/api/jobs/search",
        params={"q": "Python", "level": "Entry", "top_k": "10", "strict_filters": "false"},
    )
    assert r_get_relaxed.status_code == 200
    assert fake_storage.last_kwargs["strict_filters"] is False
    assert r_get_relaxed.json()["total_matches"] == 4

    r_post_relaxed = client.post(
        "/api/jobs/search",
        json={"keyword": "Python", "levels": ["Entry"], "top_k": 10, "strict_filters": False},
    )
    assert r_post_relaxed.status_code == 200
    assert fake_storage.last_kwargs["strict_filters"] is False
    assert r_post_relaxed.json()["total_matches"] == 4

    r_cv_relaxed = client.post(
        "/api/jobs/cv-search",
        files={"file": ("entry_cv_relaxed.txt", cv_bytes, "text/plain")},
        data={"level": "Entry", "top_k": "10", "strict_filters": "false"},
    )
    assert r_cv_relaxed.status_code == 200
    assert fake_storage.last_kwargs["strict_filters"] is False
    assert r_cv_relaxed.json()["total_matches"] == 4

    # 5. Empty string strict_filters on multipart form preserves True; invalid value returns 422
    r_cv_empty = client.post(
        "/api/jobs/cv-search",
        files={"file": ("entry_cv_empty.txt", cv_bytes, "text/plain")},
        data={"level": "Entry", "top_k": "10", "strict_filters": ""},
    )
    assert r_cv_empty.status_code == 200
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert r_cv_empty.json()["total_matches"] == 1

    r_cv_bad_bool = client.post(
        "/api/jobs/cv-search",
        files={"file": ("entry_cv_bad.txt", cv_bytes, "text/plain")},
        data={"level": "Entry", "strict_filters": "not_a_bool"},
    )
    assert r_cv_bad_bool.status_code == 422


def test_openapi_schema_locations_platforms_and_strict_defaults():
    """F-T1-05: /api/jobs/openapi.json has 9 locations, 14 platforms ('all' first), array-$ref without anyOf, strict_filters=True."""
    app.openapi_schema = None
    client = TestClient(app)
    resp = client.get("/api/jobs/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    comps = schema["components"]["schemas"]

    # 9 unique canonical locations, 14 platforms with "all" first
    loc_enum = comps["JobLocationFilter"]["enum"]
    assert loc_enum == list(CANONICAL_LOCATIONS)
    assert len(loc_enum) == 9

    plat_enum = comps["JobPlatformFilter"]["enum"]
    assert len(plat_enum) == 14
    assert plat_enum[0] == "all"

    # GET /api/jobs/search params: array of $ref without anyOf, strict_filters defaults to True
    get_params = {p["name"]: p["schema"] for p in schema["paths"]["/api/jobs/search"]["get"]["parameters"]}
    for field_name, enum_name in (
        ("location", "JobLocationFilter"),
        ("level", "JobLevelFilter"),
        ("platform", "JobPlatformFilter"),
    ):
        assert "anyOf" not in get_params[field_name]
        assert get_params[field_name]["type"] == "array"
        assert get_params[field_name]["items"] == {"$ref": f"#/components/schemas/{enum_name}"}
    assert get_params["strict_filters"]["default"] is True

    # POST /api/jobs/cv-search form fields: array of $ref without anyOf, strict_filters defaults to True
    cv_ref = schema["paths"]["/api/jobs/cv-search"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
    cv_props = comps[cv_ref.split("/")[-1]]["properties"]
    for field_name, enum_name in (
        ("location", "JobLocationFilter"),
        ("level", "JobLevelFilter"),
        ("platform", "JobPlatformFilter"),
    ):
        assert "anyOf" not in cv_props[field_name]
        assert cv_props[field_name]["type"] == "array"
        assert cv_props[field_name]["items"] == {"$ref": f"#/components/schemas/{enum_name}"}
    assert cv_props["strict_filters"]["default"] is True

    # JobSearchRequest JSON schema strict_filters default is True
    assert comps["JobSearchRequest"]["properties"]["strict_filters"]["default"] is True
