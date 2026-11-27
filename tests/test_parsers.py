import pytest
from crawler.parsers.base import clean_html, parse_salary_text
from crawler.parsers.vietnamworks import VietnamWorksParser
from crawler.parsers.itviec import ITviecParser
from crawler.parsers.topcv import TopCVParser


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


def test_itviec_parser():
    parser = ITviecParser()
    sample_html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@context": "http://schema.org",
          "@type": "JobPosting",
          "title": "Fullstack Engineer",
          "hiringOrganization": {
            "name": "Acme Software",
            "logo": "https://example.com/acme.png"
          },
          "datePosted": "2026-09-15",
          "validThrough": "2026-10-15",
          "skills": "React, Python, AWS",
          "description": "<p>Join our core engineering team.</p>",
          "jobLocation": [{
            "address": {
              "addressLocality": "Quận 1",
              "addressRegion": "Hồ Chí Minh"
            }
          }],
          "baseSalary": {
            "currency": "USD",
            "value": { "value": "1500 - 2500" }
          }
        }
        </script>
      </head>
      <body>
        <h1>Fullstack Engineer</h1>
      </body>
    </html>
    """
    job = parser.parse(sample_html, url="https://itviec.com/it-jobs/fullstack-engineer-acme-9876")
    assert job is not None
    assert job.id == "itviec:9876"
    assert job.source == "itviec"
    assert job.title == "Fullstack Engineer"
    assert job.company_name == "Acme Software"
    assert "React" in job.skills
    assert "Python" in job.skills
    assert "Hồ Chí Minh" in job.locations[0]
    assert job.salary.min_value == 1500
    assert "Join our core engineering team" in job.description_text


def test_topcv_parser():
    parser = TopCVParser()
    sample_html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@context": "http://schema.org/",
          "@type": "JobPosting",
          "title": "Backend Golang Developer",
          "hiringOrganization": {
            "name": "Fintech Global"
          },
          "description": "<h2>Chi tiết</h2><p>Phát triển hệ thống thanh toán.</p>"
        }
        </script>
      </head>
      <body>
        <div class="job-detail__info--item">Mức lương: 25 - 35 triệu</div>
        <div class="job-detail__info--item">Kinh nghiệm: 2 năm</div>
        <div class="job-detail__info--item">Địa điểm: Hà Nội</div>
      </body>
    </html>
    """
    job = parser.parse(sample_html, url="https://www.topcv.vn/viec-lam/golang-developer/554433.html")
    assert job is not None
    assert job.id == "topcv:554433"
    assert job.source == "topcv"
    assert job.title == "Backend Golang Developer"
    assert job.company_name == "Fintech Global"
    assert job.salary.currency == "VND"
    assert job.salary.min_value == 25_000_000
    assert job.salary.max_value == 35_000_000
    assert job.experience == "2 năm"
    assert "Hà Nội" in job.locations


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


def test_timviec365_parser():
    from crawler.parsers.timviec365 import TimViec365Parser
    parser = TimViec365Parser()
    sample_html = """
    <html>
      <body>
        <div class="boxTitleNameNtd">
          <h1 class="titleNew">DevOps Engineer (AWS/K8s)</h1>
          <span>30.000.000 VNĐ</span>
        </div>
        <a href="/cong-ty-tech-co12345">Công ty Công Nghệ Sao Mai</a>
        <div class="item_info">Hà Nội</div>
        <h2 class="titleInfoSpecific">Mô tả công việc</h2>
        <div class="box_content"><p>Xây dựng hệ thống CI/CD và quản lý cluster Kubernetes.</p></div>
        <h2 class="titleInfoSpecific">Yêu cầu</h2>
        <div class="box_content"><p>Có kinh nghiệm với Docker, Terraform và AWS.</p></div>
        <p class="txtHanNop">Hạn nộp hồ sơ: 30/11/2026</p>
      </body>
    </html>
    """
    job = parser.parse(sample_html, url="https://timviec365.vn/devops-engineer-p556677.html")
    assert job is not None
    assert job.id == "timviec365:556677"
    assert job.source == "timviec365"
    assert job.title == "DevOps Engineer (AWS/K8s)"
    assert job.company_name == "Công ty Công Nghệ Sao Mai"
    assert "Hà Nội" in job.locations
    assert job.role_category == "devops_cloud"
    assert not job.is_closed
    assert job.expired_date == "30/11/2026"


def test_indeed_parser():
    from crawler.parsers.indeed import IndeedParser
    parser = IndeedParser()
    sample_html = """
    <html>
      <head>
        <script>
        window._initialData = {
          "autoOpenTwoPaneViewjobResponse": {
            "body": {
              "jobKey": "abc12345",
              "jobTitle": "Data Scientist",
              "companyName": "Data Insights Co.",
              "jobLocation": "Đà Nẵng",
              "datePublished": "2026-10-08T10:00:00Z",
              "jobInfoWrapperModel": {
                "jobInfoModel": {
                  "sanitizedJobDescription": "<p>Analyze big data models with Python and SQL.</p>"
                }
              }
            }
          }
        };
        </script>
      </head>
      <body></body>
    </html>
    """
    job = parser.parse(sample_html, url="https://vn.indeed.com/jobs?q=data&vjk=abc12345")
    assert job is not None
    assert job.id == "indeed:abc12345"
    assert job.source == "indeed"
    assert job.title == "Data Scientist"
    assert job.company_name == "Data Insights Co."
    assert "Đà Nẵng" in job.locations
    assert job.role_category == "data"
    assert not job.is_closed


def test_job123_parser_locations_and_dates():
    from crawler.parsers.job123 import OneTwoThreeJobParser

    parser = OneTwoThreeJobParser()
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "JobPosting",
          "title": "Senior Python Engineer",
          "hiringOrganization": {"@type": "Organization", "name": "Tech123"},
          "jobLocation": [
            {"@type": "Place", "address": {"addressLocality": "Quận 1", "addressRegion": "Hồ Chí Minh"}},
            {"@type": "Place", "name": "Hà Nội"}
          ],
          "datePosted": "2026-10-05",
          "validThrough": "2026-10-15T23:59:59Z",
          "description": "<p>Build backend services.</p>"
        }
        </script>
      </head>
    </html>
    """
    job = parser.parse(html, url="https://123job.vn/viec-lam/senior-python-abc123")
    assert job is not None
    assert job.posted_date == "2026-10-05"
    assert job.expired_date == "2026-10-15T23:59:59Z"
    assert any("Hồ Chí Minh" in loc for loc in job.locations)
    assert "Hà Nội" in job.locations

    # HTML fallback location
    html_fallback = """
    <html><body>
      <h1>Backend Java Developer</h1>
      <a class="company-name">JavaCorp</a>
      <div class="location">Đà Nẵng</div>
      <div class="job-detail"><p>Java Spring Boot</p></div>
    </body></html>
    """
    job_fb = parser.parse(html_fallback, url="https://123job.vn/viec-lam/java-dev-xyz999")
    assert job_fb is not None
    assert "Đà Nẵng" in job_fb.locations


def test_jobsgo_parser_locations_and_dates():
    from crawler.parsers.jobsgo import JobsGOParser

    parser = JobsGOParser()
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "JobPosting",
          "title": "Machine Learning Engineer",
          "hiringOrganization": {"@type": "Organization", "name": "JobsGO AI"},
          "jobLocation": {
            "@type": "Place",
            "address": {"addressLocality": "Cầu Giấy", "addressRegion": "Hà Nội"}
          },
          "datePosted": "2026-10-06",
          "validThrough": "2026-10-16",
          "description": "Train ML models."
        }
        </script>
      </head>
    </html>
    """
    job = parser.parse(html, url="https://jobsgo.vn/viec-lam/ml-engineer-445566.html")
    assert job is not None
    assert job.posted_date == "2026-10-06"
    assert job.expired_date == "2026-10-16"
    assert any("Hà Nội" in loc for loc in job.locations)

    html_fallback = """
    <html><body>
      <h1>Frontend React Developer</h1>
      <div class="company-name">ReactCo</div>
      <span class="location">Hồ Chí Minh</span>
      <div class="job-detail">Build React UI</div>
    </body></html>
    """
    job_fb = parser.parse(html_fallback, url="https://jobsgo.vn/viec-lam/react-dev-778899.html")
    assert job_fb is not None
    assert "Hồ Chí Minh" in job_fb.locations


def test_vieclam24h_parser_locations_and_dates():
    from crawler.parsers.vieclam24h import Vieclam24hParser

    parser = Vieclam24hParser()
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "JobPosting",
          "title": "DevOps Engineer",
          "hiringOrganization": {"@type": "Organization", "name": "Cloud24h"},
          "jobLocation": [
            {"@type": "Place", "address": {"addressRegion": "Đà Nẵng"}}
          ],
          "datePosted": "2026-10-07",
          "validThrough": "2026-10-17T23:59:59+07:00",
          "description": "Manage Kubernetes clusters."
        }
        </script>
      </head>
    </html>
    """
    job = parser.parse(html, url="https://vieclam24h.vn/it/devops-id112233.html")
    assert job is not None
    assert job.posted_date == "2026-10-07"
    assert job.expired_date == "2026-10-17T23:59:59+07:00"
    assert "Đà Nẵng" in job.locations

    html_fallback = """
    <html><body>
      <h1>QA Automation Engineer</h1>
      <div class="company-name">QA24h</div>
      <div class="job-location">Hà Nội</div>
      <div class="job-detail">Write pytest & playwright</div>
    </body></html>
    """
    job_fb = parser.parse(html_fallback, url="https://vieclam24h.vn/it/qa-id334455.html")
    assert job_fb is not None
    assert "Hà Nội" in job_fb.locations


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
