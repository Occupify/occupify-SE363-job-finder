import json
import random
from pathlib import Path
from typing import Dict, Any, List

SAMPLE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_jobs.json"


def get_sample_jobs() -> List[Dict[str, Any]]:
    if SAMPLE_DATA_PATH.exists():
        with open(SAMPLE_DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def generate_mock_job(job_id_num: int = 1) -> Dict[str, Any]:
    titles = [
        "Senior Python Backend Engineer",
        "Data Engineer (Kafka / Spark)",
        "Machine Learning AI Engineer",
        "DevOps Cloud Specialist",
        "Frontend React / Next.js Developer",
        "Fullstack Software Engineer",
    ]
    skills_pool = [
        ["Python", "FastAPI", "PostgreSQL", "Docker"],
        ["Apache Spark", "Kafka", "Data Engineering", "SQL"],
        ["PyTorch", "Transformers", "NLP", "Python"],
        ["Kubernetes", "AWS", "CI/CD", "Terraform", "Docker"],
        ["React", "TypeScript", "Next.js", "TailwindCSS"],
    ]
    idx = job_id_num % len(titles)
    return {
        "id": f"mock:{job_id_num}",
        "source": "mock_generator",
        "original_id": str(job_id_num),
        "url": f"https://occupify.mock/jobs/{job_id_num}",
        "title": titles[idx],
        "company_name": f"InnovateTech Corp #{job_id_num}",
        "locations": ["Ho Chi Minh City", "Hybrid"],
        "salary_raw": "30,000,000 - 45,000,000 VND",
        "salary_currency": "VND",
        "salary_min": 30000000.0,
        "salary_max": 45000000.0,
        "skills": skills_pool[idx],
        "job_level": "Senior",
        "employment_type": "Full-time",
        "experience": f"{random.randint(1, 5)} years",
        "role_category": "software",
        "description_text": f"Exciting opportunity for {titles[idx]} to work on high-scale distributed systems.",
        "requirements_text": f"Solid hands-on experience with {', '.join(skills_pool[idx])}.",
    }
