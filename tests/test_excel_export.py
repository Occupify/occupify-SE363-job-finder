import tempfile
from pathlib import Path
import openpyxl

from crawler.models.job import JobPosting, SalaryInfo
from crawler.storage.sqlite_storage import SQLiteStorage
from crawler.storage.exporter import DataExporter


def make_job(source: str, job_id: str, title: str) -> JobPosting:
    return JobPosting(
        id=f"{source}:{job_id}",
        source=source,
        original_id=job_id,
        url=f"https://example.com/{source}/{job_id}",
        title=title,
        company_name="Tech Co",
        locations=["Hồ Chí Minh", "Hà Nội"],
        salary=SalaryInfo(raw="30 - 45 triệu", min_value=30_000_000, max_value=45_000_000, currency="VND"),
        skills=["Python", "FastAPI", "Docker"],
        role_category="software",
        description_text="Developing backend systems.",
    )


def test_multisheet_excel_export():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        excel_path = Path(tmpdir) / "jobs.xlsx"

        storage = SQLiteStorage(db_path)
        # Add sample jobs for active platforms
        storage.save_job(make_job("vietnamworks", "101", "Senior Python Dev"))
        storage.save_job(make_job("topdev", "303", "DevOps Cloud Architect"))
        storage.save_job(make_job("careerlink", "404", "AI Specialist"))
        storage.save_job(make_job("joboko", "505", "Backend Golang Engineer"))
        storage.save_job(make_job("devwork", "606", "Data Analyst"))

        counts = DataExporter.export_to_multisheet_excel(db_path, excel_path)

        assert excel_path.exists()
        assert counts.get("VietnamWorks") == 1
        assert counts.get("TopDev") == 1
        assert counts.get("CareerLink") == 1
        assert counts.get("Joboko") == 1
        assert counts.get("Devwork") == 1

        wb = openpyxl.load_workbook(excel_path)
        for expected_sheet in ["VietnamWorks", "TopDev", "CareerLink", "Joboko", "Devwork"]:
            assert expected_sheet in wb.sheetnames

        ws_cl = wb["CareerLink"]
        assert ws_cl.cell(row=1, column=1).value == "ID"
        assert ws_cl.cell(row=2, column=1).value == "careerlink:404"
        assert ws_cl.cell(row=2, column=2).value == "AI Specialist"

        ws_jk = wb["Joboko"]
        assert ws_jk.cell(row=2, column=1).value == "joboko:505"

        ws_dw = wb["Devwork"]
        assert ws_dw.cell(row=2, column=1).value == "devwork:606"
