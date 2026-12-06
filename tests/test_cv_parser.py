import io
import time
import zipfile
from typing import List

import docx
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from services.cv_parser import (
    CVParser,
    CVTooLargeError,
    EmptyCVContentError,
    MAX_CV_SIZE_BYTES,
    MAX_DOCX_UNCOMPRESSED_BYTES,
    MAX_PDF_PAGES,
    MAX_SCAN_CHARS,
    ParsedCVProfile,
    UnsupportedCVFormatError,
)


def _make_pdf_bytes(pages_text: List[str]) -> bytes:
    """Create a valid in-memory PDF containing the given page strings."""
    writer = pypdf.PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in pages_text:
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_docx_bytes(paragraphs: List[str], table_rows: List[List[str]] = None) -> bytes:
    """Create a valid in-memory DOCX containing paragraphs and optional table cells."""
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_constants_and_exception_hierarchy():
    assert MAX_CV_SIZE_BYTES == 5 * 1024 * 1024
    assert MAX_DOCX_UNCOMPRESSED_BYTES == 25 * 1024 * 1024
    assert MAX_PDF_PAGES == 30
    assert MAX_SCAN_CHARS == 50_000

    assert issubclass(CVTooLargeError, ValueError)
    assert issubclass(UnsupportedCVFormatError, ValueError)
    assert issubclass(EmptyCVContentError, ValueError)


def test_parse_valid_txt_vietnamese_utf8_bom():
    parser = CVParser()
    cv_text = (
        "Nguyễn Văn A - Senior Backend Engineer\n"
        "Kinh nghiệm: 2.5 năm kinh nghiệm phát triển hệ thống.\n"
        "Kỹ năng: Python, FastAPI, PostgreSQL, Docker, Kubernetes, C++, C#, CI/CD.\n"
        "Địa điểm làm việc: Hồ Chí Minh, Đà Nẵng hoặc Remote.\n"
    )
    payload = b"\xef\xbb\xbf" + cv_text.encode("utf-8")

    profile = parser.parse_bytes(payload, "resume_vi.txt", content_type="text/plain")

    assert isinstance(profile, ParsedCVProfile)
    assert profile.filename == "resume_vi.txt"
    assert profile.char_count > 0
    assert len(profile.summary_text) <= 1000
    assert "Python" in profile.skills
    assert "FastAPI" in profile.skills
    assert "PostgreSQL" in profile.skills
    assert "Docker" in profile.skills
    assert "Kubernetes" in profile.skills
    assert "C++" in profile.skills
    assert "C#" in profile.skills
    assert "CI/CD" in profile.skills
    assert profile.experience_years == 2.5
    assert profile.inferred_level == "Senior"
    assert profile.inferred_role in {"software", "devops_cloud"}
    assert set(profile.locations) == {"Hồ Chí Minh", "Đà Nẵng", "Remote"}


def test_parse_valid_txt_latin1_fallback():
    parser = CVParser()
    # 0xe9 ('é') in latin-1 is invalid standalone UTF-8 byte
    payload = b"R\xe9sum\xe9 - Java Developer, 3+ years experience, Hanoi"

    profile = parser.parse_bytes(payload, "latin1_cv.txt")

    assert "Java" in profile.skills
    assert profile.experience_years == 3.0
    assert profile.inferred_level == "Middle"
    assert profile.locations == ["Hà Nội"]


def test_parse_valid_docx_paragraphs_and_tables():
    parser = CVParser()
    docx_bytes = _make_docx_bytes(
        paragraphs=[
            "Tran Thi B",
            "Machine Learning Engineer with 5 yrs experience",
            "Location: Ho Chi Minh, Remote",
        ],
        table_rows=[
            ["Core Skills", "PyTorch, TensorFlow, LLM, NLP, Python"],
            ["Infra", "AWS, Docker"],
        ],
    )

    profile = parser.parse_bytes(docx_bytes, "candidate.DOCX")

    assert profile.filename == "candidate.DOCX"
    assert "PyTorch" in profile.skills
    assert "TensorFlow" in profile.skills
    assert "LLM" in profile.skills
    assert "NLP" in profile.skills
    assert "Python" in profile.skills
    assert "AWS" in profile.skills
    assert "Docker" in profile.skills
    assert profile.experience_years == 5.0
    assert profile.inferred_role == "ai"
    assert profile.inferred_level == "Senior"
    assert set(profile.locations) == {"Hồ Chí Minh", "Remote"}


def test_parse_valid_pdf_and_page_limit():
    parser = CVParser()
    pdf_bytes = _make_pdf_bytes(
        [
            "Senior Data Engineer 5+ years experience. Skills: Python, Spark, Airflow, SQL. Binh Duong."
        ]
    )

    profile = parser.parse_bytes(pdf_bytes, "cv.pdf", content_type="application/pdf")

    assert profile.filename == "cv.pdf"
    assert "Python" in profile.skills
    assert "Spark" in profile.skills
    assert "Airflow" in profile.skills
    assert "SQL" in profile.skills
    assert profile.experience_years == 5.0
    assert profile.inferred_role == "data"
    assert profile.inferred_level == "Senior"
    assert profile.locations == ["Bình Dương"]

    # Page 31 should be ignored due to MAX_PDF_PAGES = 30
    pages = ["Junior Python Developer in Hanoi."] * 30 + ["Kubernetes Rust Terraform"]
    many_pages_pdf = _make_pdf_bytes(pages)
    capped_profile = parser.parse_bytes(many_pages_pdf, "long.pdf")
    assert "Python" in capped_profile.skills
    assert "Kubernetes" not in capped_profile.skills
    assert "Rust" not in capped_profile.skills


def test_file_too_large_raises_413_error():
    parser = CVParser()
    oversized = b"A" * (MAX_CV_SIZE_BYTES + 1)

    with pytest.raises(CVTooLargeError):
        parser.parse_bytes(oversized, "huge.txt")


def test_exact_max_size_txt_succeeds():
    parser = CVParser()
    prefix = b"Python Developer 2 years experience "
    exact = prefix + b"a" * (MAX_CV_SIZE_BYTES - len(prefix))
    assert len(exact) == MAX_CV_SIZE_BYTES

    profile = parser.parse_bytes(exact, "exact.txt")
    assert profile.char_count == MAX_CV_SIZE_BYTES
    assert len(profile.summary_text) == 1000
    assert "Python" in profile.skills


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("avatar.png", b"\x89PNG\r\n\x1a\ncontent"),
        ("malware.exe", b"MZ\x90\x00binary"),
        ("legacy.doc", b"\xd0\xcf\x11\xe0legacy"),
        ("noextension", b"Python Developer"),
        ("fake.pdf", b"Not actually a PDF file, just text"),
        ("fake.docx", b"Not a zip archive at all"),
        ("binary.txt", b"Python\x00Developer\x00Binary"),
    ],
)
def test_unsupported_format_and_magic_byte_failures(filename, payload):
    parser = CVParser()
    with pytest.raises(UnsupportedCVFormatError):
        parser.parse_bytes(payload, filename)


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("empty.txt", b""),
        ("empty.pdf", b""),
        ("whitespace.txt", b"   \n\t\r\n   "),
        ("utf8_bom_only.txt", b"\xef\xbb\xbf   \n "),
        ("corrupt.pdf", b"%PDF-1.4\n1 0 obj\n<< /corrupt"),
        ("corrupt.docx", b"PK\x03\x04corrupted_zip_payload"),
    ],
)
def test_empty_or_corrupt_content_raises_422_error(filename, payload):
    parser = CVParser()
    with pytest.raises(EmptyCVContentError):
        parser.parse_bytes(payload, filename)


def test_valid_zip_missing_document_xml_raises_empty_error():
    parser = CVParser()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("hello.txt", b"not a docx package")

    with pytest.raises(EmptyCVContentError):
        parser.parse_bytes(buf.getvalue(), "not_a_docx.docx")


def test_docx_zip_bomb_rejected():
    parser = CVParser()
    buf = io.BytesIO()
    # > 25 MB uncompressed of zeros compresses to ~25 KB (well below 5 MB file limit)
    bomb_data = b"\x00" * (MAX_DOCX_UNCOMPRESSED_BYTES + 1024 * 1024)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", bomb_data)

    payload = buf.getvalue()
    assert len(payload) < MAX_CV_SIZE_BYTES
    assert payload.startswith(b"PK\x03\x04")

    with pytest.raises(EmptyCVContentError, match="safety limit"):
        parser.parse_bytes(payload, "bomb.docx")


def test_skill_word_boundaries_and_special_tokens():
    parser = CVParser()
    # "Django" must not match "Go"; "PostgreSQL" must not match "SQL"; "JavaScript" must not match "Java"
    payload = b"Backend Engineer using Django, PostgreSQL, JavaScript, Next.js, Node.js, .NET"
    profile = parser.parse_bytes(payload, "skills.txt")

    assert "Django" in profile.skills
    assert "PostgreSQL" in profile.skills
    assert "JavaScript" in profile.skills
    assert "Next.js" in profile.skills
    assert "Node.js" in profile.skills
    assert ".NET" in profile.skills
    assert "Go" not in profile.skills
    assert "SQL" not in profile.skills
    assert "Java" not in profile.skills


def test_experience_years_and_fractional_level_inference():
    parser = CVParser()
    # 2.5 years without Senior keyword should infer Middle (not Senior from "5" in "2.5")
    payload = b"Backend Engineer. 2.5 years of experience building APIs with Python."
    profile = parser.parse_bytes(payload, "mid.txt")
    assert profile.experience_years == 2.5
    assert profile.inferred_level == "Middle"

    # Ignore age and calendar years
    age_payload = b"Fresher Developer, 23 years old, graduated 2024. Python, Git."
    age_profile = parser.parse_bytes(age_payload, "age.txt")
    assert age_profile.experience_years is None
    assert age_profile.inferred_level == "Fresher"


def test_redos_performance_on_200kb_pathological_text():
    parser = CVParser()
    # Pathological repeated patterns (digits, spaces, punctuation, partial skill/exp prefixes)
    chunk = "9999   ++++   years   nam   kinh   C++   JavaScript   1234567890   ---   "
    pathological = (chunk * 3000).encode("utf-8")
    assert len(pathological) >= 200 * 1024

    start = time.perf_counter()
    profile = parser.parse_bytes(pathological, "redos.txt")
    elapsed = time.perf_counter() - start

    assert elapsed < 0.2, f"CV parsing took too long: {elapsed:.4f}s"
    assert profile.char_count > 150_000
    assert len(profile.summary_text) <= 1000


def test_scan_chars_bound_ignores_tail_beyond_limit():
    parser = CVParser()
    head = ("Python developer. " * 3000)[:MAX_SCAN_CHARS]
    tail = " Rust Kubernetes Terraform"
    payload = (head + tail).encode("utf-8")

    profile = parser.parse_bytes(payload, "bounded.txt")

    assert "Python" in profile.skills
    assert "Rust" not in profile.skills
    assert "Kubernetes" not in profile.skills
    assert "Terraform" not in profile.skills
