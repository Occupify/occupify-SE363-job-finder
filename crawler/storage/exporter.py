import csv
from pathlib import Path
from typing import List, Optional, Dict
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from crawler.models.job import JobPosting
from crawler.storage.sqlite_storage import SQLiteStorage


class DataExporter:
    @staticmethod
    def export_to_csv(jobs: List[JobPosting], output_file: Path | str) -> None:
        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not jobs:
            return

        fieldnames = list(jobs[0].to_flat_dict().keys())
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for job in jobs:
                writer.writerow(job.to_flat_dict())

    @staticmethod
    def export_from_db_to_csv(db_path: Path | str, output_file: Path | str, source: Optional[str] = None) -> int:
        db = SQLiteStorage(db_path)
        with db._get_connection() as conn:
            if source:
                cursor = conn.execute("SELECT * FROM jobs WHERE source = ? ORDER BY crawled_at DESC", (source,))
            else:
                cursor = conn.execute("SELECT * FROM jobs ORDER BY crawled_at DESC")
            rows = cursor.fetchall()
            if not rows:
                return 0

            fieldnames = [description[0] for description in cursor.description]
            path = Path(output_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(fieldnames)
                for row in rows:
                    writer.writerow(list(row))
            return len(rows)

    @staticmethod
    def export_to_multisheet_excel(db_path: Path | str, output_file: Path | str) -> Dict[str, int]:
        """
        Exports jobs from SQLite into a multi-sheet Excel file (.xlsx)
        with distinct sheets corresponding to VietnamWorks, ITviec, CareerLink, TimViec365, and Indeed.
        """
        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)

        db = SQLiteStorage(db_path)
        source_mapping = {
            "vietnamworks": "VietnamWorks",
            "itviec": "ITviec",
            "careerlink": "CareerLink",
            "timviec365": "TimViec365",
            "indeed": "Indeed",
            "topcv": "TopCV",
        }

        columns = [
            ("ID", "id"),
            ("Title", "title"),
            ("Company", "company_name"),
            ("Role Domain", "role_category"),
            ("Locations", "locations"),
            ("Salary", "salary_raw"),
            ("Min Salary", "salary_min"),
            ("Max Salary", "salary_max"),
            ("Currency", "salary_currency"),
            ("Skills", "skills"),
            ("Job Level", "job_level"),
            ("Employment Type", "employment_type"),
            ("Experience", "experience"),
            ("Posted Date", "posted_date"),
            ("Deadline", "expired_date"),
            ("URL", "url"),
            ("Description", "description_text"),
            ("Requirements", "requirements_text"),
            ("Crawled At", "crawled_at"),
        ]

        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # Remove default blank sheet

        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        header_align = Alignment(horizontal="center", vertical="center", wrap_text=False)

        sheet_counts: Dict[str, int] = {}

        with db._get_connection() as conn:
            # Check available columns in database table
            cursor = conn.execute("PRAGMA table_info(jobs)")
            existing_table_cols = {row["name"] for row in cursor.fetchall()}
            valid_cols = [c for c in columns if c[1] in existing_table_cols]

            for source_key, sheet_title in source_mapping.items():
                # Query records for this source
                col_names = ", ".join([col[1] for col in valid_cols])
                cursor = conn.execute(
                    f"SELECT {col_names} FROM jobs WHERE source = ? ORDER BY crawled_at DESC",
                    (source_key,),
                )
                rows = cursor.fetchall()

                # If TopCV has 0 rows, skip sheet to keep focus on the 5 target portals
                if source_key == "topcv" and len(rows) == 0:
                    continue

                ws = wb.create_sheet(title=sheet_title)
                ws.views.sheetView[0].showGridLines = True

                # Write header row
                headers = [col[0] for col in valid_cols]
                ws.append(headers)

                # Style header
                for col_idx in range(1, len(headers) + 1):
                    cell = ws.cell(row=1, column=col_idx)
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = header_align

                sheet_counts[sheet_title] = len(rows)

                for r in rows:
                    ws.append(list(r))

                # Auto-fit column widths with limits
                for col in ws.columns:
                    col_letter = get_column_letter(col[0].column)
                    max_len = 0
                    for cell in col[:50]:  # sample up to 50 rows
                        val = str(cell.value or "")
                        if "\n" in val:
                            val = val.split("\n")[0]
                        max_len = max(max_len, len(val))
                    ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

                # Freeze header row
                ws.freeze_panes = "A2"

        wb.save(path)
        return sheet_counts
