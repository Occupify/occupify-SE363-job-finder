import re
from abc import ABC, abstractmethod
from typing import Optional
from bs4 import BeautifulSoup
from crawler.models.job import JobPosting, SalaryInfo


def clean_html(html_str: Optional[str]) -> str:
    """Strips tags and formats paragraphs/lists cleanly."""
    if not html_str:
        return ""
    soup = BeautifulSoup(html_str, "html.parser")
    # Remove script and style elements
    for element in soup(["script", "style", "noscript"]):
        element.extract()

    # Replace block level tags with newlines
    for block in soup.find_all(["p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]):
        block.insert_before("\n")

    text = soup.get_text()
    # Normalize multiple newlines and spaces
    lines = [line.strip() for line in text.splitlines()]
    clean_text = "\n".join(line for line in lines if line)
    return clean_text.strip()


def parse_salary_text(raw: Optional[str]) -> SalaryInfo:
    """Parses Vietnamese and international salary expressions."""
    if not raw or not raw.strip():
        return SalaryInfo(raw="", is_negotiable=True)

    raw_clean = raw.strip()
    lower = raw_clean.lower()

    if any(k in lower for k in ["thoả thuận", "thỏa thuận", "negotiable", "cạnh tranh", "competitive"]):
        return SalaryInfo(raw=raw_clean, is_negotiable=True)

    currency = "VND"
    if "usd" in lower or "$" in raw:
        currency = "USD"

    # Match patterns like: "15 - 20 triệu", "1,000 - 2,500 USD", "Tới 30 triệu", "Trên 50 triệu"
    # Convert 'triệu' to VND numbers if necessary
    min_val: Optional[float] = None
    max_val: Optional[float] = None

    if "triệu" in lower:
        # e.g., 15 - 20 triệu or tới 30 triệu
        numbers = re.findall(r"(\d+(?:[.,]\d+)?)", lower)
        if len(numbers) >= 2:
            min_val = float(numbers[0].replace(",", ".")) * 1_000_000
            max_val = float(numbers[1].replace(",", ".")) * 1_000_000
        elif len(numbers) == 1:
            val = float(numbers[0].replace(",", ".")) * 1_000_000
            if any(k in lower for k in ["tới", "lên tới", "đến", "dưới", "up to"]):
                max_val = val
            else:
                min_val = val
    elif currency == "USD":
        numbers = re.findall(r"(\d+(?:[.,]\d+)?)", raw.replace(",", ""))
        if len(numbers) >= 2:
            min_val = float(numbers[0])
            max_val = float(numbers[1])
        elif len(numbers) == 1:
            val = float(numbers[0])
            if any(k in lower for k in ["up to", "tới", "lên tới", "đến"]):
                max_val = val
            else:
                min_val = val

    return SalaryInfo(
        raw=raw_clean,
        currency=currency,
        min_value=min_val,
        max_value=max_val,
        is_negotiable=False,
    )


class BaseParser(ABC):
    @abstractmethod
    def parse(self, raw_input: dict | str) -> Optional[JobPosting]:
        """Parse raw response (dict or HTML string) into a JobPosting model."""
        pass
