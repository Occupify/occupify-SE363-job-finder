import io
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
            "similarity": 0.89,
        },
        {
            "id": "topdev:202",
            "source": "topdev",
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
            "similarity": 0.65,
        },
    ]


class _FakeEmbedder:
    dim = 1024

    def embed_query(self, query: str):
        return [0.05] * 1024


class _FakeStorage:
    def __init__(self, rows=None, error=None):
        self.rows = rows if rows is not None else _sample_candidates()
        self.error = error
        self.last_kwargs = None

    def count(self):
        return len(self.rows)

    def query_knn_cosine(self, **kwargs):
        self.last_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return list(self.rows)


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
    assert "/api/v1/jobs/search" not in paths
    assert "/healthz" not in paths
    assert "/readyz" not in paths


def test_cv_search_txt_docx_and_xgb_reranking(monkeypatch):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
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
            "platform": "itviec,topcv",
            "top_k": "2",
            "strict_filters": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ranking_model"] == "xgb_ranker"
    assert "Python" in body["extracted_profile"]["skills"]
    assert body["extracted_profile"]["experience_years"] == 4.0
    assert body["target_platforms"] == ["itviec", "topcv"]
    assert body["total_matches"] == 2
    assert body["jobs"][0]["rank_score"] is not None
    assert body["jobs"][0]["platform"] in ("itviec", "topdev")
    assert fake_storage.last_kwargs["strict_filters"] is True
    assert fake_storage.last_kwargs["platforms"] == ["itviec", "topcv"]
    assert fake_storage.last_kwargs["level"] == "Senior"
    assert fake_storage.last_kwargs["locations"] == ["Hồ Chí Minh"]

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


def test_cv_search_validation_413_415_422(monkeypatch):
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", _FakeStorage())
    monkeypatch.setattr(api_mod, "cv_parser", api_mod.CVParser())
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


def test_keyword_and_filter_search_post_and_get(monkeypatch):
    fake_storage = _FakeStorage()
    monkeypatch.setattr(api_mod, "embedder", _FakeEmbedder())
    monkeypatch.setattr(api_mod, "storage", fake_storage)
    monkeypatch.setattr(api_mod, "ranker", _FakeRanker())
    client = TestClient(app)

    # GET /api/jobs/search strictly filters on location, level, and platform
    resp_get = client.get(
        "/api/jobs/search",
        params={
            "q": "Python Backend",
            "location": "Hồ Chí Minh",
            "level": "Senior",
            "platform": "itviec,vietnamworks",
            "strict_filters": "true",
            "top_k": 5,
        },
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

    # POST /api/jobs/search with platform, use_reranker=True, and SQLi payload safety
    resp_post = client.post(
        "/api/jobs/search",
        json={
            "keyword": "Python'; DROP TABLE jobs; --",
            "location": "' OR 1=1 --",
            "platform": "topcv",
            "use_reranker": True,
            "top_k": 2,
        },
    )
    assert resp_post.status_code == 200
    data_post = resp_post.json()
    assert data_post["ranking_model"] == "xgb_ranker"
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
