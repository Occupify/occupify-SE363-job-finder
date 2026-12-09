"""Secure CV parsing and profile extraction service.

Extracts structured candidate attributes (skills, experience, level, role,
locations, and summary) from uploaded PDF, DOCX, and TXT resumes with strict
input size, magic-byte, zip-bomb, page-count, and ReDoS bounds.
"""

import io
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import docx
from docx.opc.exceptions import OpcError, PackageNotFoundError
from lxml import etree
import pypdf
from pypdf.errors import PyPdfError
from pydantic import BaseModel, Field

from crawler.models.level_matcher import LevelNormalizer
from crawler.models.role_matcher import RoleClassifier

MAX_CV_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # 25 MB zip-bomb guard
MAX_PDF_PAGES = 30
MAX_SCAN_CHARS = 50_000
SUMMARY_MAX_CHARS = 1000

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class CVTooLargeError(ValueError):
    """Raised when an uploaded CV exceeds MAX_CV_SIZE_BYTES (maps to HTTP 413)."""


class UnsupportedCVFormatError(ValueError):
    """Raised when file extension, magic bytes, or payload format is unsupported (maps to HTTP 415)."""


class EmptyCVContentError(ValueError):
    """Raised when CV content is empty, unreadable, corrupt, or unsafe (maps to HTTP 422)."""


class ParsedCVProfile(BaseModel):
    """Normalized candidate profile extracted from a CV."""

    filename: str
    char_count: int
    skills: List[str] = Field(default_factory=list)
    inferred_role: Optional[str] = None
    inferred_level: Optional[str] = None
    experience_years: Optional[float] = None
    locations: List[str] = Field(default_factory=list)
    summary_text: str


# Mapping from lowercase match token -> canonical display skill name
_SKILL_ALIASES: Dict[str, str] = {
    # Languages
    "python": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "c++": "C++",
    "c#": "C#",
    "php": "PHP",
    "ruby": "Ruby",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "scala": "Scala",
    "dart": "Dart",
    # Frontend & Mobile
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "vue": "Vue",
    "vuejs": "Vue",
    "vue.js": "Vue",
    "angular": "Angular",
    "flutter": "Flutter",
    "react native": "React Native",
    "tailwind css": "Tailwind CSS",
    "redux": "Redux",
    # Backend & Frameworks
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring boot": "Spring Boot",
    "spring": "Spring",
    "laravel": "Laravel",
    "nestjs": "NestJS",
    "express": "Express",
    ".net": ".NET",
    "dotnet": ".NET",
    "asp.net": "ASP.NET",
    # Databases & Data Engineering
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "kafka": "Kafka",
    "rabbitmq": "RabbitMQ",
    "spark": "Spark",
    "pyspark": "Spark",
    "hadoop": "Hadoop",
    "airflow": "Airflow",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "sql": "SQL",
    "etl": "ETL",
    "power bi": "Power BI",
    "tableau": "Tableau",
    # DevOps & Cloud
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "terraform": "Terraform",
    "ansible": "Ansible",
    "linux": "Linux",
    "git": "Git",
    "ci/cd": "CI/CD",
    "jenkins": "Jenkins",
    "github actions": "GitHub Actions",
    "nginx": "Nginx",
    # AI / ML
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "keras": "Keras",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "xgboost": "XGBoost",
    "llm": "LLM",
    "nlp": "NLP",
    "computer vision": "Computer Vision",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "langchain": "LangChain",
    "huggingface": "HuggingFace",
    "opencv": "OpenCV",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "rag": "RAG",
    # APIs & Architecture
    "graphql": "GraphQL",
    "rest": "REST",
    "restful": "REST",
    "grpc": "gRPC",
    "microservices": "Microservices",
}

# Longest patterns first so e.g. "JavaScript" precedes "Java" and "PostgreSQL" precedes "SQL".
_SORTED_SKILL_TOKENS = sorted(_SKILL_ALIASES.keys(), key=len, reverse=True)
_SKILL_REGEX = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(tok) for tok in _SORTED_SKILL_TOKENS) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Bounded, non-backtracking experience regex for English and Vietnamese CVs.
_EXP_REGEX = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(\d{1,2}(?:\.\d{1,2})?)"
    r"\s{0,2}\+?"
    r"(?:\s{0,2}[-–]\s{0,2}\d{1,2}(?:\.\d{1,2})?)?"
    r"\s{0,3}"
    r"(?:years?(?!\s{1,3}old\b)|yrs?\.?|năm(?:\s{1,3}(?:kinh\s{1,3}nghiệm|làm\s{1,3}việc|exp))?|nam\s{1,3}(?:kinh\s{1,3}nghiem|lam\s{1,3}viec|exp))"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_LOCATION_RULES: List[Tuple[str, List[str]]] = [
    ("Hồ Chí Minh", ["ho chi minh", "tp.hcm", "tp hcm", "tphcm", "hcmc", "hcm", "sai gon", "saigon"]),
    ("Hà Nội", ["ha noi", "hanoi", "tp.hn", "tp hn"]),
    ("Đà Nẵng", ["da nang", "danang"]),
    ("Cần Thơ", ["can tho", "cantho"]),
    ("Hải Phòng", ["hai phong", "haiphong"]),
    ("Bình Dương", ["binh duong"]),
    ("Remote", ["remote", "work from home", "wfh"]),
]

_LOCATION_ALIAS_MAP: Dict[str, str] = {
    alias: canonical
    for canonical, aliases in _LOCATION_RULES
    for alias in aliases
}
_SORTED_LOC_ALIASES = sorted(_LOCATION_ALIAS_MAP.keys(), key=len, reverse=True)
_LOCATION_REGEX = re.compile(
    r"(?<![a-z0-9_])(" + "|".join(re.escape(a) for a in _SORTED_LOC_ALIASES) + r")(?![a-z0-9_])"
)


def _normalize_vn(text: str) -> str:
    """Fold Vietnamese diacritics (including đ/Đ) and lowercase for matching."""
    if not text:
        return ""
    folded = text.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFD", folded)
        if unicodedata.category(c) != "Mn"
    ).lower()


class CVParser:
    """Parses uploaded CV bytes (.pdf, .docx, .txt) into a ParsedCVProfile."""

    def __init__(self, role_classifier: Optional[RoleClassifier] = None) -> None:
        self._role_classifier = role_classifier or RoleClassifier()

    def parse_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
    ) -> ParsedCVProfile:
        """Validate, extract text, and infer structured profile fields from raw CV bytes."""
        if len(content) > MAX_CV_SIZE_BYTES:
            raise CVTooLargeError(
                f"CV file size ({len(content)} bytes) exceeds {MAX_CV_SIZE_BYTES} byte limit."
            )
        if len(content) == 0:
            raise EmptyCVContentError("Uploaded CV file is empty.")

        safe_filename = Path(filename).name if filename else ""
        ext = Path(safe_filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise UnsupportedCVFormatError(
                f"Unsupported CV extension '{ext or 'none'}'. Allowed: .pdf, .docx, .txt."
            )

        raw_text = self._extract_text(content, ext)
        cleaned = self._clean_text(raw_text)
        if not cleaned:
            raise EmptyCVContentError("CV contains no readable text content.")

        scan_text = cleaned[:MAX_SCAN_CHARS]
        skills = self._extract_skills(scan_text)
        experience_years = self._extract_experience_years(scan_text)
        locations = self._extract_locations(scan_text)
        inferred_role = self._role_classifier.classify(scan_text, skills)

        # Pass integer year string so LevelNormalizer.parse_min_exp_years does not
        # misread the fractional digit of e.g. "2.5 years" as 5 years.
        exp_str = f"{int(experience_years)} years" if experience_years is not None else None
        inferred_level = LevelNormalizer.normalize(
            title=scan_text[:700],
            raw_level=None,
            experience=exp_str,
            requirements=scan_text[:2000],
        )

        return ParsedCVProfile(
            filename=safe_filename,
            char_count=len(cleaned),
            skills=skills,
            inferred_role=inferred_role,
            inferred_level=inferred_level,
            experience_years=experience_years,
            locations=locations,
            summary_text=cleaned[:SUMMARY_MAX_CHARS],
        )

    def _extract_text(self, content: bytes, ext: str) -> str:
        if ext == ".pdf":
            return self._extract_pdf(content)
        if ext == ".docx":
            return self._extract_docx(content)
        return self._extract_txt(content)

    def _extract_pdf(self, content: bytes) -> str:
        if b"%PDF-" not in content[:1024]:
            raise UnsupportedCVFormatError("Invalid PDF header: missing %PDF- signature.")

        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                reader.decrypt("")
            pages_text = [
                page.extract_text() or ""
                for page in reader.pages[:MAX_PDF_PAGES]
            ]
        except (PyPdfError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise EmptyCVContentError("Unable to read PDF content.") from exc

        return "\n".join(pages_text)

    def _extract_docx(self, content: bytes) -> str:
        if not content.startswith(b"PK\x03\x04"):
            raise UnsupportedCVFormatError("Invalid DOCX header: missing ZIP signature.")

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise EmptyCVContentError("Archive uncompressed size exceeds safety limit.")
        except EmptyCVContentError:
            raise
        except (zipfile.BadZipFile, OSError, EOFError, ValueError) as exc:
            raise EmptyCVContentError("Invalid or corrupt DOCX archive.") from exc

        try:
            document = docx.Document(io.BytesIO(content))
        except (PackageNotFoundError, OpcError, etree.XMLSyntaxError, zipfile.BadZipFile, OSError, ValueError, KeyError) as exc:
            raise EmptyCVContentError("Unable to parse DOCX document.") from exc

        parts: List[str] = [p.text for p in document.paragraphs if p.text]
        seen_cells = set()
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    if cell.text:
                        parts.append(cell.text)
        return "\n".join(parts)

    def _extract_txt(self, content: bytes) -> str:
        if b"\x00" in content:
            raise UnsupportedCVFormatError("Binary payload rejected for .txt file.")

        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise EmptyCVContentError("Unable to decode text file.")

    @staticmethod
    def _clean_text(raw: str) -> str:
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in normalized.split("\n")]
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty).strip()

    @staticmethod
    def _extract_skills(text: str) -> List[str]:
        found: List[str] = []
        seen = set()
        for match in _SKILL_REGEX.finditer(text):
            canonical = _SKILL_ALIASES[match.group(1).lower()]
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)
        return found

    @staticmethod
    def _extract_experience_years(text: str) -> Optional[float]:
        matches: List[float] = []
        for match in _EXP_REGEX.finditer(text):
            try:
                years = float(match.group(1))
            except ValueError:
                continue
            if 0.0 <= years <= 50.0:
                matches.append(years)
        return max(matches) if matches else None

    @staticmethod
    def _extract_locations(text: str) -> List[str]:
        norm = _normalize_vn(text)
        found: List[str] = []
        seen = set()
        for match in _LOCATION_REGEX.finditer(norm):
            canonical = _LOCATION_ALIAS_MAP[match.group(1)]
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)
        return found
