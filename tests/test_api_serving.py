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


def test_market_graph_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/market-graph")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "nodes" in data
    assert "edges" in data
    assert "company_clusters" in data
    assert len(data["nodes"]) > 0
    assert len(data["company_clusters"]) == 5

    # Filtering by higher bridge threshold should not increase edge count
    filtered = client.get("/api/v1/market-graph", params={"min_bridge_weight": 0.9})
    assert filtered.status_code == 200
    assert len(filtered.json()["edges"]) <= len(data["edges"])


def test_market_graph_hot_reload_on_file_update(tmp_path, monkeypatch):
    import os
    import services.api_serving as api_mod
    from ml_training.graph.build_vn_market_graph import _atomic_write_json

    graph_file = tmp_path / "vn_market_graph.json"
    v1 = {
        "summary": {"raw_crawled_jobs": 10},
        "nodes": [{"id": "role:ai", "name": "ai", "type": "role", "job_count": 10}],
        "edges": [],
        "company_clusters": [],
    }
    _atomic_write_json(str(graph_file), v1)

    monkeypatch.setattr(api_mod, "MARKET_GRAPH_PATH", graph_file)
    monkeypatch.setattr(api_mod, "_market_graph_cache", None)
    monkeypatch.setattr(api_mod, "_market_graph_mtime", None)

    client = TestClient(app)
    res1 = client.get("/api/v1/market-graph")
    assert res1.status_code == 200
    assert res1.json()["summary"]["raw_crawled_jobs"] == 10

    # Simulate post-crawl atomic update with a newer mtime
    v2 = {
        "summary": {"raw_crawled_jobs": 25},
        "nodes": [
            {"id": "role:ai", "name": "ai", "type": "role", "job_count": 20},
            {"id": "role:data", "name": "data", "type": "role", "job_count": 5},
        ],
        "edges": [],
        "company_clusters": [],
    }
    _atomic_write_json(str(graph_file), v2)
    old_mtime = graph_file.stat().st_mtime
    os.utime(graph_file, (old_mtime + 5, old_mtime + 5))

    # Next GET automatically reloads without restarting FastAPI
    res2 = client.get("/api/v1/market-graph")
    assert res2.status_code == 200
    assert res2.json()["summary"]["raw_crawled_jobs"] == 25
    assert len(res2.json()["nodes"]) == 2

    # Explicit reload endpoint also works
    res_reload = client.post("/api/v1/market-graph/reload")
    assert res_reload.status_code == 200
    assert res_reload.json()["status"] == "reloaded"
    assert res_reload.json()["num_nodes"] == 2


def test_load_jobs_dataframe_from_sqlite(tmp_path):
    import sqlite3
    from ml_training.graph.build_vn_market_graph import load_jobs_dataframe

    db_path = tmp_path / "test_jobs.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                role_category TEXT,
                company_name TEXT,
                skills TEXT,
                title TEXT,
                is_closed INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO jobs VALUES ('1', 'ai', 'VNG', 'Python, PyTorch', 'AI Engineer', 0)"
        )
        conn.execute(
            "INSERT INTO jobs VALUES ('2', '', 'FPT Software', 'React, TypeScript', 'Frontend Developer', 0)"
        )
        conn.execute(
            "INSERT INTO jobs VALUES ('3', 'data', 'Closed Corp', 'SQL', 'Data Engineer', 1)"
        )

    df_active = load_jobs_dataframe(source="sqlite", sqlite_path=str(db_path), active_only=True)
    assert len(df_active) == 2
    assert set(df_active["Cong_Ty"]) == {"VNG", "FPT Software"}
    # Missing role_category should be auto-inferred by RoleClassifier
    fpt_row = df_active[df_active["Cong_Ty"] == "FPT Software"].iloc[0]
    assert fpt_row["Nganh_Nghe"] == "software"

    df_all = load_jobs_dataframe(source="sqlite", sqlite_path=str(db_path), active_only=False)
    assert len(df_all) == 3


def test_cors_headers_present():
    client = TestClient(app)
    res = client.options(
        "/api/v1/market-graph",
        headers={
            "Origin": "https://occupify.tienvm.dpdns.org",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.status_code == 200
    assert "access-control-allow-origin" in res.headers


def test_cv_parse_endpoint():
    import base64

    client = TestClient(app)
    sample_cv = (
        "Nguyen Van A - Senior Backend Developer with 5 years of experience. "
        "Core skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes, AWS."
    )
    response = client.post(
        "/api/v1/cv/parse",
        json={"filename": "nguyen_van_a_cv.pdf", "extracted_text": sample_cv},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "nguyen_van_a_cv.pdf"
    lower_skills = [s.lower() for s in data["skills"]]
    assert "python" in lower_skills
    assert "fastapi" in lower_skills
    assert data["level"] == "Senior"
    assert data["experience_years"] == 5.0

    # Also verify base64 plain text decoding path
    b64_payload = base64.b64encode(
        "Junior AI Engineer 1.5 years experience with PyTorch, NLP and Generative AI.".encode("utf-8")
    ).decode("ascii")
    res_b64 = client.post(
        "/api/v1/cv/parse",
        json={"filename": "ai_resume.txt", "content_base64": b64_payload},
    )
    assert res_b64.status_code == 200
    b64_data = res_b64.json()
    assert b64_data["level"] == "Junior"
    assert any("pytorch" in s.lower() for s in b64_data["skills"])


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
