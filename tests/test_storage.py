import tempfile
from pathlib import Path
from crawler.models.job import JobPosting, SalaryInfo
from crawler.storage.jsonl_storage import JSONLStorage
from crawler.storage.sqlite_storage import SQLiteStorage
from crawler.storage.exporter import DataExporter


def create_sample_job(job_id: str, source: str) -> JobPosting:
    return JobPosting(
        id=f"{source}:{job_id}",
        source=source,
        original_id=job_id,
        url=f"https://example.com/{job_id}",
        title=f"Sample Job {job_id}",
        company_name="Sample Inc",
        locations=["Hồ Chí Minh"],
        salary=SalaryInfo(raw="20 triệu", min_value=20_000_000, currency="VND"),
        skills=["Python", "SQL"],
        description_text="Sample JD text",
    )


def test_jsonl_storage():
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "test.jsonl"
        storage = JSONLStorage(jsonl_path)

        job1 = create_sample_job("1", "vietnamworks")
        job2 = create_sample_job("2", "topdev")

        storage.append(job1)
        storage.append_batch([job2])

        loaded = storage.load_all()
        assert len(loaded) == 2
        assert loaded[0].id == "vietnamworks:1"
        assert loaded[1].id == "topdev:2"

        ids = storage.get_existing_ids()
        assert "vietnamworks:1" in ids
        assert "topdev:2" in ids


def test_sqlite_storage():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        storage = SQLiteStorage(db_path)

        job1 = create_sample_job("1", "vietnamworks")
        job2 = create_sample_job("2", "joboko")

        storage.save_job(job1)
        storage.save_batch([job2])

        # Test duplicate upsert
        job1_updated = create_sample_job("1", "vietnamworks")
        job1_updated.title = "Updated Title"
        storage.save_job(job1_updated)

        counts = storage.count_by_source()
        assert counts.get("vietnamworks") == 1
        assert counts.get("joboko") == 1

        ids = storage.get_existing_ids()
        assert len(ids) == 2


def test_exporter():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        csv_path = Path(tmpdir) / "out.csv"

        storage = SQLiteStorage(db_path)
        storage.save_job(create_sample_job("1", "topdev"))

        count = DataExporter.export_from_db_to_csv(db_path, csv_path)
        assert count == 1
        assert csv_path.exists()
        content = csv_path.read_text(encoding="utf-8-sig")
        assert "topdev:1" in content
