import pytest
from crawler.models.job import JobPosting, SalaryInfo
from services.embedder import format_job_text, JobEmbedder
from services.storage.pgvector_storage import PgVectorStorage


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

