import re
import unicodedata
from typing import Optional, Literal

CanonicalLevel = Literal["Entry", "Fresher", "Junior", "Middle", "Senior"]

def strip_accents(s: str) -> str:
    """Removes diacritics/accents from Vietnamese text and converts to lowercase."""
    if not s:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    ).lower()


def parse_min_exp_years(text: str) -> float:
    """Extracts numeric minimum experience requirement in years from text."""
    if not text:
        return -1.0
    clean = strip_accents(text)
    if "khong yeu cau" in clean or "duoi 1 nam" in clean or "chua co kinh nghiem" in clean:
        return 0.0
    m = re.search(r"(\d+)(?:\s*[-–]\s*\d+)?\s*(?:nam|year)", clean)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return -1.0


class LevelNormalizer:
    """
    Normalizes job postings into one of the 5 canonical levels:
    - Entry: intern, trainee, thực tập sinh, sinh viên, học việc
    - Fresher: fresher, mới tốt nghiệp, fresh graduate, 0 năm exp
    - Junior: junior, 1-2 năm exp
    - Middle: middle, mid, chuyên viên, 2-4 năm exp
    - Senior: senior, lead, principal, architect, trưởng nhóm, expert, 5+ năm exp
    """

    @staticmethod
    def normalize(
        title: str = "",
        raw_level: Optional[str] = None,
        experience: Optional[str] = None,
        requirements: Optional[str] = None,
    ) -> CanonicalLevel:
        t_clean = strip_accents(f"{title} {raw_level or ''}")
        exp_text = f"{experience or ''} {requirements or ''}"

        # 1. Highest precedence: Explicit Seniority Keywords in Title / Raw Level
        if re.search(r"\b(senior|sr|lead|team lead|tech lead|principal|architect|director|truong phong|truong nhom|giam doc|expert|chuyen gia)\b", t_clean):
            return "Senior"

        if re.search(r"\b(intern|internship|thuc tap|thuc tap sinh|trainee|sinh vien|hoc viec)\b", t_clean):
            return "Entry"

        if re.search(r"\b(fresher|fresh graduate|moi tot nghiep)\b", t_clean):
            return "Fresher"

        if re.search(r"\b(junior|jr)\b", t_clean):
            return "Junior"

        if re.search(r"\b(middle|mid|mid-level|chuyen vien)\b", t_clean):
            return "Middle"

        # 2. Experience-based inference
        exp_years = parse_min_exp_years(f"{exp_text} {title}")
        if exp_years >= 5.0:
            return "Senior"
        elif exp_years >= 2.0:
            return "Middle"
        elif exp_years >= 1.0:
            return "Junior"
        elif exp_years >= 0.0:
            return "Fresher"

        # 3. Default fallback based on common titles
        if "nhan vien" in t_clean or "engineer" in t_clean or "developer" in t_clean:
            return "Middle"

        return "Junior"
