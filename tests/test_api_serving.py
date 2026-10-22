import pytest
from fastapi.testclient import TestClient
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
    # Formula: 20% skills + 30% semantic + 30% experience + 20% role
    skills_sc = 1.0
    sem_sc = 0.80
    exp_sc = 1.0
    role_sc = 1.0

    # Expected: 0.2*1.0 + 0.3*0.8 + 0.3*1.0 + 0.2*1.0 = 0.2 + 0.24 + 0.3 + 0.2 = 0.94
    final = compute_final_score(skills_sc, sem_sc, exp_sc, role_sc)
    assert final == pytest.approx(0.94, abs=1e-4)

    # All 1.0 -> 1.0
    assert compute_final_score(1.0, 1.0, 1.0, 1.0) == 1.0

    # All 0.0 -> 0.0
    assert compute_final_score(0.0, 0.0, 0.0, 0.0) == 0.0

    # Test weight contributions individually:
    # 20% skills alone
    assert compute_final_score(1.0, 0.0, 0.0, 0.0) == pytest.approx(0.20, abs=1e-4)
    # 30% semantic alone
    assert compute_final_score(0.0, 1.0, 0.0, 0.0) == pytest.approx(0.30, abs=1e-4)
    # 30% experience alone
    assert compute_final_score(0.0, 0.0, 1.0, 0.0) == pytest.approx(0.30, abs=1e-4)
    # 20% role alone
    assert compute_final_score(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.20, abs=1e-4)


def test_metrics_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "system_performance" in data
    assert "ai_quality" in data
    assert "formula_weights" in data["ai_quality"]
    weights = data["ai_quality"]["formula_weights"]
    assert weights["skills_match"] == 0.20
    assert weights["semantic_search"] == 0.30
    assert weights["experience"] == 0.30
    assert weights["role"] == 0.20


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
        assert "final_score" in first_job
        assert "semantic_score" in first_job
        assert "skills_score" in first_job
        assert "experience_score" in first_job
        assert "role_score" in first_job
