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
        # Add sample jobs for each of the platforms
        storage.save_job(make_job("vietnamworks", "101", "Senior Python Dev"))
        storage.save_job(make_job("itviec", "303", "DevOps Cloud Architect"))
        storage.save_job(make_job("careerlink", "404", "AI Specialist"))
        storage.save_job(make_job("timviec365", "505", "Backend Golang Engineer"))
        storage.save_job(make_job("indeed", "606", "Data Analyst"))

        counts = DataExporter.export_to_multisheet_excel(db_path, excel_path)

        assert excel_path.exists()
        assert counts.get("VietnamWorks") == 1
        assert counts.get("ITviec") == 1
        assert counts.get("CareerLink") == 1
        assert counts.get("TimViec365") == 1
        assert counts.get("Indeed") == 1

        wb = openpyxl.load_workbook(excel_path)
        for expected_sheet in ["VietnamWorks", "ITviec", "CareerLink", "TimViec365", "Indeed"]:
            assert expected_sheet in wb.sheetnames

        ws_cl = wb["CareerLink"]
        assert ws_cl.cell(row=1, column=1).value == "ID"
        assert ws_cl.cell(row=2, column=1).value == "careerlink:404"
        assert ws_cl.cell(row=2, column=2).value == "AI Specialist"

        ws_tv = wb["TimViec365"]
        assert ws_tv.cell(row=2, column=1).value == "timviec365:505"

        ws_ind = wb["Indeed"]
        assert ws_ind.cell(row=2, column=1).value == "indeed:606"
