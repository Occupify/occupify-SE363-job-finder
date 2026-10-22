import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional, Dict, List, Literal

logger = logging.getLogger(__name__)

CategoryType = Literal["software", "ai", "data", "devops_cloud", "project"]

def strip_accents(s: str) -> str:
    """Removes diacritics/accents from Vietnamese text and converts to lowercase."""
    if not s:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    ).lower()


# Core domain keywords & stems
CORE_DOMAIN_KEYWORDS: Dict[CategoryType, List[str]] = {
    "ai": [
        "ai", "artificial intelligence", "machine learning", "deep learning",
        "nlp", "computer vision", "llm", "generative ai", "genai", "tri tue nhan tao",
        "hoc may", "data science", "prompt engineer", "langchain", "pytorch",
        "tensorflow", "keras", "huggingface"
    ],
    "data": [
        "data", "du lieu", "bi", "business intelligence", "data engineer",
        "data analyst", "data scientist", "database", "dba", "sql", "snowflake",
        "bigquery", "etl", "khoa hoc du lieu", "power bi", "tableau", "analytics",
        "data warehouse", "dwh", "data modeler", "data quality"
    ],
    "devops_cloud": [
        "devops", "cloud", "aws", "azure", "gcp", "sre", "sysadmin", "system engineer",
        "infrastructure", "ha tang", "quan tri he thong", "quan tri mang", "network",
        "kubernetes", "k8s", "docker", "ci/cd", "security", "an ninh mang", "cyber security",
        "information security", "linux", "cloud engineer", "cloud developer"
    ],
    "project": [
        "scrum", "agile", "project manager", "product manager", "product owner",
        "business analyst", "ba", "brse", "bridge engineer", "quan ly du an",
        "quan ly san pham", "phan tich nghiep vu", "delivery manager", "scrum master"
    ],
    "software": [
        "software", "phan mem", "backend", "frontend", "fullstack", "mobile", "ios",
        "android", "flutter", "react", "reactjs", "react native", "vue", "angular",
        "java", "python", "c#", ".net", "dotnet", "c++", "php", "golang", "go",
        "laravel", "spring", "nodejs", "node", "developer", "dev", "lap trinh",
        "tester", "test", "qa", "qc", "kiem thu", "embedded", "nhung", "it support",
        "web developer", "engineer", "ky su", "it helpdesk", "it officer"
    ],
}


class RoleClassifier:
    """
    Classifies job postings into one of the 5 canonical domains:
    - software
    - ai
    - data
    - devops_cloud
    - project
    Matches words/stems inside title and skills (accent-insensitive).
    """

    def __init__(self, roles_path: Optional[Path] = None):
        if roles_path is None:
            repo_root = Path(__file__).resolve().parent.parent.parent
            p1 = repo_root / "data" / "mappings" / "roles.json"
            p2 = repo_root / "roles.json"
            p3 = Path(__file__).resolve().parent.parent / "roles.json"
            p4 = repo_root / "config" / "roles.json"
            for p in [p1, p2, p3, p4]:
                if p.exists():
                    roles_path = p
                    break
            if roles_path is None:
                roles_path = p1

        self.roles_path = roles_path
        self.taxonomy: Dict[str, List[str]] = self._load_taxonomy()

    def _load_taxonomy(self) -> Dict[str, List[str]]:
        if not self.roles_path.exists():
            return {}

        try:
            with open(self.roles_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading roles taxonomy: {e}")
            return {}

    def classify(self, title: str, skills: Optional[List[str]] = None) -> Optional[CategoryType]:
        """
        Classifies a job based on words in title and skills into a canonical domain.
        Priority order: ai > data > devops_cloud > project > software
        """
        if not title:
            return None

        skills_str = " ".join(skills or []) if skills else ""
        combined = f"{title} {skills_str}".lower()
        combined_clean = strip_accents(combined)

        order: List[CategoryType] = ["ai", "data", "devops_cloud", "project", "software"]

        # 1. Check against taxonomy words & core keywords
        for cat in order:
            # Combine core keywords and words from taxonomy
            kw_list = list(CORE_DOMAIN_KEYWORDS.get(cat, []))
            tax_keywords = self.taxonomy.get(cat, [])
            for t_kw in tax_keywords:
                t_low = t_kw.lower().strip()
                if t_low and t_low not in kw_list:
                    kw_list.append(t_low)

            for kw in kw_list:
                kw_low = kw.lower().strip()
                kw_clean = strip_accents(kw_low)

                # For short acronyms (<= 3 chars, e.g. ai, bi, ba, go, qa, qc, k8s), require word boundary
                if len(kw_clean) <= 3:
                    pattern = r"(?:\b|_)" + re.escape(kw_clean) + r"(?:\b|_)"
                    if re.search(pattern, combined_clean):
                        return cat
                else:
                    if kw_low in combined or kw_clean in combined_clean:
                        return cat

        return None
