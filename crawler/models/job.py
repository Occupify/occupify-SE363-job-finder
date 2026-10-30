from datetime import datetime, timezone
from typing import Optional, List, Literal
from pydantic import BaseModel, Field


class SalaryInfo(BaseModel):
    raw: Optional[str] = None
    currency: Optional[str] = "VND"
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    is_negotiable: bool = False


class JobPosting(BaseModel):
    id: str = Field(description="Unique composite ID format: source:original_id")
    source: Literal[
        "vietnamworks",
        "itviec",
        "careerlink",
        "timviec365",
        "indeed",
        "topcv",
        "topdev",
        "glints",
        "123job",
        "ybox",
        "jobsgo",
        "vieclam24h",
        "careerviet",
    ]
    original_id: str
    url: str
    title: str
    company_name: str
    company_logo: Optional[str] = None
    locations: List[str] = Field(default_factory=list)
    salary: SalaryInfo = Field(default_factory=SalaryInfo)
    skills: List[str] = Field(default_factory=list)
    job_level: Optional[str] = None
    employment_type: Optional[str] = None
    experience: Optional[str] = None
    role_category: Optional[Literal["software", "ai", "data", "devops_cloud", "project"]] = None
    description_text: str = ""
    description_html: Optional[str] = None
    requirements_text: Optional[str] = None
    benefits: List[str] = Field(default_factory=list)
    posted_date: Optional[str] = None
    expired_date: Optional[str] = None
    is_closed: bool = False
    crawled_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def model_post_init(self, __context) -> None:
        from crawler.models.level_matcher import LevelNormalizer
        # Standardize job_level into the 5 canonical levels: Entry, Fresher, Junior, Middle, Senior
        if not self.job_level or self.job_level not in ["Entry", "Fresher", "Junior", "Middle", "Senior"]:
            self.job_level = LevelNormalizer.normalize(
                title=self.title,
                raw_level=self.job_level,
                experience=self.experience,
                requirements=self.requirements_text,
            )
        # Automatically classify role_category if not set
        if not self.role_category:
            from crawler.models.role_matcher import RoleClassifier
            classifier = RoleClassifier()
            self.role_category = classifier.classify(self.title, self.skills)

    def to_flat_dict(self) -> dict:
        """Flattens nested fields for tabular display and CSV/SQLite storage."""
        return {
            "id": self.id,
            "source": self.source,
            "original_id": self.original_id,
            "url": self.url,
            "title": self.title,
            "company_name": self.company_name,
            "company_logo": self.company_logo or "",
            "locations": ", ".join(self.locations),
            "salary_raw": self.salary.raw or "",
            "salary_currency": self.salary.currency or "",
            "salary_min": self.salary.min_value,
            "salary_max": self.salary.max_value,
            "salary_is_negotiable": 1 if self.salary.is_negotiable else 0,
            "skills": ", ".join(self.skills),
            "job_level": self.job_level or "",
            "employment_type": self.employment_type or "",
            "experience": self.experience or "",
            "role_category": self.role_category or "",
            "is_closed": 1 if self.is_closed else 0,
            "description_text": self.description_text,
            "requirements_text": self.requirements_text or "",
            "benefits": "; ".join(self.benefits),
            "posted_date": self.posted_date or "",
            "expired_date": self.expired_date or "",
            "crawled_at": self.crawled_at.isoformat(),
        }
