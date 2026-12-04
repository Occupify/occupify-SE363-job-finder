import pytest
from crawler.parsers.base import clean_html, parse_salary_text
from crawler.parsers.vietnamworks import VietnamWorksParser


def test_clean_html():
    raw = "<p>First paragraph.</p><br><ul><li>Item 1</li><li>Item 2</li></ul><script>alert('bad')</script>"
    cleaned = clean_html(raw)
    assert "First paragraph." in cleaned
    assert "Item 1" in cleaned
    assert "Item 2" in cleaned
    assert "alert" not in cleaned


def test_parse_salary_text():
    # Test Vietnamese range
    s1 = parse_salary_text("15 - 20 triệu")
    assert s1.currency == "VND"
    assert s1.min_value == 15_000_000
    assert s1.max_value == 20_000_000
    assert not s1.is_negotiable

    # Test USD range
    s2 = parse_salary_text("1,500 - 3,000 USD")
    assert s2.currency == "USD"
    assert s2.min_value == 1500
    assert s2.max_value == 3000

    # Test Negotiable
    s3 = parse_salary_text("Thoả thuận")
    assert s3.is_negotiable


def test_vietnamworks_parser():
    parser = VietnamWorksParser()
    sample = {
        "jobId": 123456,
        "jobTitle": "Senior Python Developer",
        "companyName": "Tech Corp",
        "companyLogo": "https://example.com/logo.png",
        "alias": "senior-python-developer",
        "jobDescription": "<p>Build scalable microservices in Python and FastAPI.</p>",
        "jobRequirement": "<p>At least 3 years experience.</p>",
        "prettySalary": "2,000 - 3,500 USD",
        "salaryMin": 2000,
        "salaryMax": 3500,
        "salaryCurrency": "USD",
        "workingLocations": [{"cityName": "Hồ Chí Minh"}],
        "skills": [{"skillName": "Python"}, {"skillName": "Docker"}],
        "benefits": [{"benefitName": "MacBook Pro"}],
        "yearsOfExperience": 3,
        "publishedDate": "2026-09-20",
    }
    job = parser.parse(sample)
    assert job is not None
    assert job.id == "vietnamworks:123456"
    assert job.source == "vietnamworks"
    assert job.title == "Senior Python Developer"
    assert job.company_name == "Tech Corp"
    assert "Hồ Chí Minh" in job.locations
    assert "Python" in job.skills
    assert "Docker" in job.skills
    assert job.salary.currency == "USD"
    assert job.salary.min_value == 2000
    assert "Build scalable microservices" in job.description_text
    assert "At least 3 years" in job.requirements_text


def test_careerlink_parser():
    from crawler.parsers.careerlink import CareerLinkParser
    parser = CareerLinkParser()
    sample_html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "JobPosting",
          "title": "Senior AI Engineer",
          "hiringOrganization": {
            "name": "AI Labs Vietnam",
            "logo": "https://example.com/logo.png"
          },
          "baseSalary": {
            "currency": "USD",
            "value": {
              "minValue": 2000,
              "maxValue": 4000
            }
          },
          "jobLocation": [
            {
              "address": {
                "addressLocality": "Hồ Chí Minh"
              }
            }
          ],
          "datePosted": "2026-10-05",
          "validThrough": "2026-11-05T23:59:59Z",
          "description": "<p>Develop GenAI and LLM pipelines.</p>"
        }
        </script>
      </head>
      <body>
        <h1 class="job-title">Senior AI Engineer</h1>
      </body>
    </html>
    """
    job = parser.parse(sample_html, url="https://www.careerlink.vn/tim-viec-lam/senior-ai-engineer/987654")
    assert job is not None
    assert job.id == "careerlink:987654"
    assert job.source == "careerlink"
    assert job.title == "Senior AI Engineer"
    assert job.company_name == "AI Labs Vietnam"
    assert job.salary.currency == "USD"
    assert job.salary.min_value == 2000
    assert job.salary.max_value == 4000
    assert "Hồ Chí Minh" in job.locations
    assert job.role_category == "ai"
    assert not job.is_closed


def test_ybox_parser_locations_and_expired_date():
    from crawler.parsers.ybox import YboxParser

    parser = YboxParser()
    # 1. Bracket tags + timeEnd
    sample_bracket = {
        "_id": "6178c488ab8ac546132b7468",
        "title": "[HCM] TechCorp Tuyển Dụng Thực Tập Sinh Software Engineer 2026",
        "nameCompany": "TechCorp Vietnam",
        "summary": "Tuyển thực tập sinh lập trình viên.",
        "timeEnd": "2026-10-18T23:59:59Z",
    }
    job1 = parser.parse(sample_bracket)
    assert job1 is not None
    assert "Hồ Chí Minh" in job1.locations
    assert job1.expired_date == "2026-10-18T23:59:59Z"

    # 2. [HN], [Đà Nẵng], [Remote] tags and city/location/expiredAt fields
    sample_fields = {
        "_id": "6178c488ab8ac546132b7469",
        "title": "[HN] [Remote] Startup AI Tuyển Data Analyst",
        "nameCompany": "Startup AI",
        "city": "Đà Nẵng",
        "summary": "Phân tích dữ liệu.",
        "expiredAt": "2026-10-19",
    }
    job2 = parser.parse(sample_fields)
    assert job2 is not None
    assert "Đà Nẵng" in job2.locations
    assert "Hà Nội" in job2.locations
    assert "Remote" in job2.locations
    assert job2.expired_date == "2026-10-19"
