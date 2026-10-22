import pytest
import tempfile
from pathlib import Path
from crawler.storage.crawler_logger import CrawlerLogger
from crawler.storage.crawler_metrics import CrawlerMetricsCollector
from crawler.models.job import JobPosting, SalaryInfo
from crawler.parsers.topdev import TopDevParser
from crawler.parsers.glints import GlintsParser
from crawler.parsers.careerviet import CareerVietParser
from crawler.parsers.jobsgo import JobsGOParser
from crawler.parsers.vieclam24h import Vieclam24hParser
from crawler.parsers.job123 import OneTwoThreeJobParser
from crawler.parsers.ybox import YboxParser


def test_crawler_logger_and_metrics_roundtrip(tmp_path):
    # Setup isolated logger
    logger = CrawlerLogger("testcrawler", logs_dir=tmp_path)
    job = JobPosting(
        id="testcrawler:9999",
        source="topcv",
        original_id="9999",
        url="https://example.com/job/9999",
        title="Senior Python Backend Developer",
        company_name="Acme Corp",
        salary=SalaryInfo(min_value=2000, max_value=3500, currency="USD"),
        description_text="Building backend APIs.",
    )

    # 1. Log a success
    logger.log_success(job, elapsed_ms=125.4)

    # 2. Log another success
    logger.log_success(job, elapsed_ms=210.6)

    # 3. Log a rate limit error (429)
    logger.log_error(error_code=429, error_message="Too Many Requests", url="https://example.com/api", elapsed_ms=50.0)

    # Verify log file contents
    log_file = tmp_path / "testcrawler.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    assert len(lines) == 3

    # Check inline format
    assert "[SUCCESS] time=125.4ms | id=testcrawler:9999" in lines[0]
    assert 'title="Senior Python Backend Developer"' in lines[0]
    assert 'company="Acme Corp"' in lines[0]
    assert "salary=\"2000.0 - 3500.0 USD\"" in lines[0]
    assert "level=Senior" in lines[0]
    assert "role=software" in lines[0]

    assert "[ERROR] time=50.0ms | code=429" in lines[2]
    assert 'message="Too Many Requests"' in lines[2]

    # Test Metrics Collector parsing
    collector = CrawlerMetricsCollector(logs_dir=tmp_path)
    metrics = collector.collect()
    assert "testcrawler" in metrics

    m = metrics["testcrawler"]
    assert m["success_count"] == 2
    assert m["error_count"] == 1
    assert m["jobs_scraped"] == 2
    assert m["block_count"] == 1
    assert m["total_requests"] == 3
    # 2 successes out of 3 requests = 66.7%
    assert m["success_rate"] == 66.7
    # (125.4 + 210.6) / 2 = 168.0 ms
    assert m["avg_latency_ms"] == 168.0


def test_topdev_parser():
    parser = TopDevParser()
    sample = {
        "id": 12345,
        "title": "Middle Frontend Developer (React)",
        "company": {"display_name": "TopDev Tech"},
        "salary": {"value": "20 - 30 triệu VND"},
        "skills": [{"name_en": "React"}, {"name_en": "TypeScript"}],
        "responsibilities_original": "Develop user-facing features using React.",
        "requirements_original": "At least 2 years React experience.",
    }
    job = parser.parse(sample)
    assert job is not None
    assert job.id == "topdev:12345"
    assert job.source == "topdev"
    assert job.title == "Middle Frontend Developer (React)"
    assert job.company_name == "TopDev Tech"
    assert "React" in job.skills
    assert job.job_level == "Middle"
    assert job.role_category == "software"
    assert "Develop user-facing features" in job.description_text


def test_glints_parser():
    parser = GlintsParser()
    sample = {
        "id": "abc-123",
        "title": "Junior Data Analyst",
        "company": {"name": "Glints Data Hub"},
        "salaries": [{"minAmount": 10000000, "maxAmount": 15000000, "currency": "VND"}],
        "description": "<p>Analyze data and build dashboards.</p>",
        "skills": [{"name": "SQL"}, {"name": "PowerBI"}],
    }
    job = parser.parse(sample, url="https://glints.com/vn/opportunities/jobs/abc-123")
    assert job is not None
    assert job.id == "glints:abc-123"
    assert job.source == "glints"
    assert job.title == "Junior Data Analyst"
    assert job.company_name == "Glints Data Hub"
    assert job.job_level == "Junior"
    assert job.role_category == "data"


def test_careerviet_parser():
    parser = CareerVietParser()
    html = """
    <html>
        <body>
            <div class="job-desc">
                <h1 class="title">DevOps Cloud Engineer</h1>
                <a class="employer-name">Global Cloud Solutions</a>
                <div class="salary">30 - 40 triệu VND</div>
                <div class="detail-box">
                    <div class="job-description">Setup AWS CI/CD pipelines with Kubernetes and Terraform.</div>
                </div>
            </div>
        </body>
    </html>
    """
    job = parser.parse(html, url="https://careerviet.vn/vi/tim-viec-lam/devops-engineer.35B9ABCD.html")
    assert job is not None
    assert job.source == "careerviet"
    assert job.title == "DevOps Cloud Engineer"
    assert job.company_name == "Global Cloud Solutions"
    assert job.job_level == "Middle"
    assert job.role_category == "devops_cloud"
    assert "Kubernetes" in job.description_text


def test_jobsgo_parser():
    parser = JobsGOParser()
    html = """
    <html>
        <head>
            <script type="application/ld+json">
            {
                "@type": "JobPosting",
                "title": "Senior AI / Machine Learning Engineer",
                "hiringOrganization": {"@type": "Organization", "name": "AI Innovations"},
                "baseSalary": {"currency": "USD", "minValue": 3000, "maxValue": 5000},
                "description": "Develop and deploy LLMs."
            }
            </script>
        </head>
    </html>
    """
    job = parser.parse(html, url="https://jobsgo.vn/viec-lam/ai-ml-engineer-123456.html")
    assert job is not None
    assert job.source == "jobsgo"
    assert job.title == "Senior AI / Machine Learning Engineer"
    assert job.company_name == "AI Innovations"
    assert job.job_level == "Senior"
    assert job.role_category == "ai"
    assert job.salary.min_value == 3000
    assert job.salary.max_value == 5000


def test_vieclam24h_parser():
    parser = Vieclam24hParser()
    html = """
    <html>
        <head>
            <script type="application/ld+json">
            {
                "@type": "JobPosting",
                "title": "Fresher Backend Golang Developer",
                "hiringOrganization": {"@type": "Organization", "name": "GoTech VN"},
                "baseSalary": {"currency": "VND", "value": {"minValue": 8000000, "maxValue": 12000000}},
                "description": "Learn and build microservices with Golang."
            }
            </script>
        </head>
    </html>
    """
    job = parser.parse(html, url="https://vieclam24h.vn/it/fresher-golang-id998877.html")
    assert job is not None
    assert job.source == "vieclam24h"
    assert job.title == "Fresher Backend Golang Developer"
    assert job.company_name == "GoTech VN"
    assert job.job_level == "Fresher"
    assert job.role_category == "software"
    assert job.salary.min_value == 8000000


def test_123job_parser():
    parser = OneTwoThreeJobParser()
    html = """
    <html>
        <head>
            <script type="application/ld+json">
            {
                "@type": "JobPosting",
                "title": "Lead IT Project Manager",
                "hiringOrganization": {"@type": "Organization", "name": "Enterprise IT"},
                "baseSalary": {"currency": "VND", "value": {"minValue": 35000000, "maxValue": 50000000}},
                "description": "Manage agile delivery teams."
            }
            </script>
        </head>
    </html>
    """
    job = parser.parse(html, url="https://123job.vn/viec-lam/lead-it-pm-k9988zz")
    assert job is not None
    assert job.source == "123job"
    assert job.title == "Lead IT Project Manager"
    assert job.company_name == "Enterprise IT"
    assert job.job_level == "Senior"
    assert job.role_category == "project"


def test_ybox_parser():
    parser = YboxParser()
    sample = {
        "_id": "6178c488ab8ac546132b7468",
        "title": "[HCM] TechCorp Tuyển Dụng Thực Tập Sinh Software Engineer 2026",
        "nameCompany": "TechCorp Vietnam",
        "summary": "Tuyển thực tập sinh lập trình viên Web và Mobile.",
        "slug": "techcorp-intern-2026",
    }
    job = parser.parse(sample)
    assert job is not None
    assert job.id == "ybox:6178c488ab8ac546132b7468"
    assert job.source == "ybox"
    assert job.title == "[HCM] TechCorp Tuyển Dụng Thực Tập Sinh Software Engineer 2026"
    assert job.company_name == "TechCorp Vietnam"
    assert job.job_level == "Entry"  # Intern/Thực tập sinh -> Entry
    assert job.role_category == "software"
