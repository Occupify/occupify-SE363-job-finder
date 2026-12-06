#!/usr/bin/env python3
"""[Step 4] VN IT Job Market Graph Cleaning, Inductive GNN Projection & Pillar 3 Case Study.

Transforms crawled Vietnam IT job postings (jobs_202610281002_tabular.csv) into a clean
Job Market Ecosystem Graph (Company - Role - Skill) projected into the 64-d GNN space:
1. Filters to 5 IT roles (software, data, devops_cloud, ai, project)
2. Backfills missing skills ('Chưa cập nhật') from job titles via canonical IT regex scanner
3. Normalizes skill aliases & duplicate VN company names; filters anonymous headhunters
4. Maps seen skills directly to JTH GNN embeddings & unseen 2025-2026/VN skills inductively
   via BAAI/bge-m3 -> trained TextInitRelationLightGCN skill_proj (1024 -> 64)
5. Computes:
   - Skill Bridges (including unseen 2026 skills like LLM / Generative AI)
   - VN Company Talent Clusters (companies competing for the same talent stack)
   - Cross-Role Bridge Skills (highest role entropy across IT domains)

Outputs:
  - ml_training/graph/artifacts/vn_market_graph.json
  - evaluation/results/vn_market_case_study.json
"""

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_training.graph.model import TextInitRelationLightGCN

DEFAULT_VN_CSV = r"d:\Occupify\dataset\dataset\jobs_202610281002_tabular.csv"
DEFAULT_CKPT = os.path.join(os.path.dirname(__file__), "artifacts", "text_init_lightgcn_full.pt")
DEFAULT_GRAPH_OUT = os.path.join(os.path.dirname(__file__), "artifacts", "vn_market_graph.json")
DEFAULT_CASE_OUT = os.path.join(REPO_ROOT, "evaluation", "results", "vn_market_case_study.json")

IT_ROLES = {"software", "data", "devops_cloud", "ai", "project"}

# Map VN 5 coarse roles -> anchor JTH roles for role-space projection
VN_TO_JTH_ROLE_ANCHORS = {
    "software": ["backend developer", "full stack developer", "frontend developer", "mobile developer"],
    "data": ["data engineer", "data analyst", "data scientist", "business intelligence developer"],
    "ai": ["machine learning engineer", "data scientist", "ai engineer"],
    "devops_cloud": ["devops engineer", "cloud engineer", "site reliability engineer", "system engineer"],
    "project": ["project manager", "product manager", "product owner", "business analyst", "scrum master"],
}

# Hybrid TextInit-GNN Domain Prototypes (50% LightGCN 64-d seed prototype + 50% BGE-M3 semantic prototype)
DOMAIN_ORDER = ["software", "devops_cloud", "ai", "management"]
DOMAIN_PROTOTYPES = {
    "software": {
        "gnn_seeds": ["java", "react", ".net", "javascript", "software testing"],
        "bge_prompt": (
            "Software engineering, backend and frontend web programming, mobile app "
            "development, REST APIs, relational and NoSQL databases, QA software testing, "
            "UI/UX design, embedded C++ systems"
        ),
        "mapped_roles": ("software",),
    },
    "devops_cloud": {
        "gnn_seeds": ["aws", "docker", "kubernetes", "linux", "cybersecurity"],
        "bge_prompt": (
            "Cloud computing, AWS Azure GCP, DevOps, CI/CD pipelines, Docker containers, "
            "Kubernetes orchestration, Linux system administration, IT infrastructure, "
            "networking, IT support, cybersecurity, DevSecOps, penetration testing, firewall"
        ),
        "mapped_roles": ("devops_cloud",),
    },
    "ai": {
        "gnn_seeds": [
            "machine learning",
            "artificial intelligence",
            "data analysis",
            "data science",
            "power bi",
        ],
        "bge_prompt": (
            "Artificial intelligence, machine learning, deep learning, large language models, "
            "generative AI, computer vision, NLP, data science, data engineering, ETL, "
            "big data, data warehousing, analytics, business intelligence"
        ),
        "mapped_roles": ("ai", "data"),
    },
    "management": {
        "gnn_seeds": ["project management", "product management", "business analysis", "scrum"],
        "bge_prompt": (
            "IT project management, product management, business analysis, Agile Scrum "
            "methodology, Jira, ERP, stakeholder management, risk management, team leadership"
        ),
        "mapped_roles": ("project",),
    },
}

# Canonical skill alias map (VN job portals -> JTH canonical names)
SKILL_ALIAS_MAP = {
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "nextjs": "next.js",
    "angularjs": "angular",
    "k8s": "kubernetes",
    "golang": "golang",
    "go": "golang",
    "ai": "artificial intelligence",
    "artificial intelligence (ai)": "artificial intelligence",
    "ai/ml": "machine learning",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "nlp",
    "cv": "computer vision",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "llms": "llm",
    "large language models": "llm",
    "ai agent": "agentic ai",
    "ai agents": "agentic ai",
    "python programming": "python",
    "java programming": "java",
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "my sql": "mysql",
    "oracle database": "oracle",
    "mssql": "sql server",
    "ms sql": "sql server",
    "microsoft sql server": "sql server",
    "mongo": "mongodb",
    "js": "javascript",
    "ts": "typescript",
    "html5": "html",
    "css3": "css",
    "dotnet": ".net",
    "asp.net": ".net",
    ".net core": ".net",
    "c#/.net": "c#",
    "c/c++": "c++",
    "powerbi": "power bi",
    "bi": "business intelligence",
    "bi tools": "business intelligence",
    "ba": "business analysis",
    "business analyst": "business analysis",
    "business analyst (phân tích nghiệp vụ)": "business analysis",
    "it business analyst": "business analysis",
    "it business analysis": "business analysis",
    "qa": "software testing",
    "qc": "software testing",
    "qa qc": "software testing",
    "qa/qc": "software testing",
    "quality assurance": "software testing",
    "quality control": "software testing",
    "tester": "software testing",
    "testing": "software testing",
    "software tester (automation & manual)": "software testing",
    "automation testing": "test automation",
    "automation test": "test automation",
    "automation tester": "test automation",
    "api testing": "test automation",
    "unit test": "unit testing",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "gcp": "google cloud platform",
    "google cloud": "google cloud platform",
    "azure cloud": "azure",
    "ci-cd": "ci/cd",
    "cicd": "ci/cd",
    "ci/cd methodologies": "ci/cd",
    "spring": "spring boot",
    "springboot": "spring boot",
    "spring core": "spring boot",
    "spring boots": "spring boot",
    "java spring": "spring boot",
    "java spring boot": "spring boot",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "airflow": "apache airflow",
    "restful api": "rest api",
    "restful": "rest api",
    "rest apis": "rest api",
    "api": "rest api",
    "api integration": "rest api",
    "microservice": "microservices",
    "microservices": "microservices",
    "microservices architecture": "microservices",
    "database": "sql",
    "cơ sở dữ liệu": "sql",
    "quản trị cơ sở dữ liệu": "sql",
    "database development": "sql",
    "cloud": "cloud computing",
    "cloud platform": "cloud computing",
    "cloud infrastructure": "cloud computing",
    "cloud solution": "cloud computing",
    "security": "cybersecurity",
    "cyber security": "cybersecurity",
    "information security": "cybersecurity",
    "it security": "cybersecurity",
    "an ninh mạng": "cybersecurity",
    "an toàn thông tin": "cybersecurity",
    "an ninh thông tin": "cybersecurity",
    "bảo mật": "cybersecurity",
    "bảo mật thông tin": "cybersecurity",
    "bảo mật hệ thống": "cybersecurity",
    "pentest": "penetration testing",
    "pentesting": "penetration testing",
    "phân tích dữ liệu": "data analysis",
    "data analytics": "data analysis",
    "data engineer": "data engineering",
    "data warehouse": "data warehousing",
    "quản trị dữ liệu": "data management",
    "quản lý dữ liệu": "data management",
    "master data management": "data management",
    "khoa học dữ liệu": "data science",
    "trí tuệ nhân tạo": "artificial intelligence",
    "học máy": "machine learning",
    "quản lý dự án": "project management",
    "it project management": "project management",
    "quản lý sản phẩm": "product management",
    "phát triển sản phẩm": "product management",
    "product development": "product management",
    "product owner": "product management",
    "product owner/product manager": "product management",
    "phân tích nghiệp vụ": "business analysis",
    "agile scrum": "agile",
    "agile methodologies": "agile",
    "scrum master": "scrum",
    "it risk management": "risk management",
    "risk & compliance": "risk management",
    "kiểm thử phần mềm": "software testing",
    "system architecture": "software architecture",
    "solution architecture": "software architecture",
    "system admin": "system administration",
    "it system administration": "system administration",
    "it administration": "system administration",
    "linux system administration": "system administration",
    "quản trị hệ thống": "system administration",
    "it infrastructure": "system administration",
    "it infrastructure and operations": "system administration",
    "it infrastructure management": "system administration",
    "it operations": "system administration",
    "infrastructure": "system administration",
    "it helpdesk": "it support",
    "it helpdesk/it support": "it support",
    "technical support": "it support",
    "network": "networking",
    "network administration": "networking",
    "network infrastructure": "networking",
    "quản trị mạng": "networking",
    "embedded": "embedded systems",
    "embedded c": "embedded systems",
    "lập trình nhúng": "embedded systems",
    "ui-ux": "ui/ux design",
    "ui/ux": "ui/ux design",
    "ux/ui": "ui/ux design",
    "design systems": "ui/ux design",
    "manage erp software": "erp",
    "sap fico": "sap",
}

JUNK_SKILLS = {
    "chưa cập nhật",
    "công nghệ thông tin",
    "cntt",
    "it",
    "information technology",
    "it phần mềm",
    "it phần cứng",
    "it system",
    "english",
    "english communication",
    "english comunication",
    "english fluency",
    "tiếng anh",
    "tiếng nhật",
    "tiếng trung",
    "tiếng hàn",
    "japanese",
    "chinese",
    "it communication/translation",
    "giao tiếp",
    "communication",
    "communication skills",
    "collaboration",
    "teamwork",
    "làm việc nhóm",
    "khác",
    "others",
    "other",
    "kỹ năng mềm",
    "soft skills",
    "problem solving",
    "problem-solving",
    "giải quyết vấn đề",
    "kỹ năng nắm bắt và giải quyết vấn đề",
    "analytical skills",
    "analytical thinking",
    "troubleshooting",
    "data-driven",
    "tư duy hệ thống",
    "office",
    "microsoft office",
    "tin học văn phòng",
    "excel",
    "word",
    "powerpoint",
    "software",
    "developer",
    "engineer",
    "kỹ sư",
    "phần mềm",
    "it - phần mềm",
    "it - phần cứng / mạng",
    "fresher accepted",
    "internship accepted",
    "junior accepted",
    "senior accepted",
    "japanese it communication",
    "chuyển đổi số",
    "digital transformation",
    # Academic majors / non-IT / overly vague labels
    "computer science",
    "khoa học máy tính",
    "electrical engineering",
    "điện tử viễn thông",
    "viễn thông",
    "điện/điện tử/viễn thông",
    "telecommunications technology",
    "kinh doanh/bán hàng",
    "kinh doanh phần mềm",
    "marketing/pr/quảng cáo",
    "digital marketing",
    "tài chính ngân hàng",
    "design",
    "governance",
    "lập trình",
    "software development",
    "software engineering",
    "phát triển phần mềm",
    "mobile apps",
    # Job titles masquerading as skills
    "backend",
    "backend developer",
    "fullstack",
    "fullstack developer",
    "software engineer",
    "ai engineer",
    "system engineer",
    "bridge engineer",
}

CYBERSECURITY_KEYWORDS = (
    "cybersecurity",
    "devsecops",
    "cloud security",
    "network security",
    "application security",
    "penetration testing",
    "firewall",
    "siem",
    "owasp",
    "iso 27001",
    "incident response",
)

HEADHUNTER_PATTERNS = [
    "navigos",
    "'s client",
    "ybox employer",
    "adecco",
    "robert walters",
    "michael page",
    "hr2b",
    "manpower",
    "first alliances",
    "talentnet",
    "jobhopin",
    "headhunt",
    "confidential",
    "ẩn danh",
    "khách hàng của",
    "client of",
    "anphabe",
    "farorecruitment",
    "faro vietnam",
    "jac recruitment",
    "rgf hr",
]

COMPANY_CANONICAL_RULES = [
    (r"mb\s*bank|ngân hàng tmcp quân đội", "MB Bank"),
    (r"bosch global software|robert bosch", "Bosch Global Software Technologies"),
    (r"fpt software", "FPT Software"),
    (r"fpt telecom", "FPT Telecom"),
    (r"fpt is|fpt information system", "FPT IS"),
    (r"vnpt|bưu chính viễn thông việt nam", "VNPT"),
    (r"mobifone", "MobiFone"),
    (r"viettel", "Viettel Group"),
    (r"vpbank|việt nam thịnh vượng", "VPBank"),
    (r"techcombank|kỹ thương việt nam", "Techcombank"),
    (r"pvcombank|ngân hàng tmcp đại chúng việt nam", "PVcomBank"),
    (r"abbank|an bình", "ABBANK"),
    (r"hdbank|phát triển tp\.?hcm", "HDBank"),
    (r"tpbank|tiên phong", "TPBank"),
    (r"sacombank|sài gòn thương tín", "Sacombank"),
    (r"vib|quốc tế việt nam", "VIB"),
    (r"msb|hàng hải việt nam", "MSB"),
    (r"acb|á châu", "ACB"),
    (r"bidv|đầu tư và phát triển việt nam", "BIDV"),
    (r"vietinbank|công thương việt nam", "VietinBank"),
    (r"vietcombank|ngoại thương việt nam", "Vietcombank"),
    (r"seabank|đông nam á", "SeABank"),
    (r"shb|sài gòn - hà nội", "SHB"),
    (r"huawei", "Huawei Vietnam"),
    (r"nab innovation|national australia bank", "NAB Innovation Centre Vietnam"),
    (r"samsung", "Samsung Vietnam"),
    (r"vng\b", "VNG Corporation"),
    (r"tma solutions", "TMA Solutions"),
    (r"kms technology", "KMS Technology"),
    (r"nashtech", "NashTech Vietnam"),
    (r"cmc global|cmc corporation|cmc telecom", "CMC Corporation"),
    (r"momo|dịch vụ di động trực tuyến", "MoMo"),
    (r"zalopay|zion", "ZaloPay"),
    (r"shopee", "Shopee Vietnam"),
    (r"grab", "Grab Vietnam"),
    (r"lg electronics|lg cns|lg vehicle", "LG Vietnam"),
    (r"panasonic", "Panasonic Vietnam"),
    (r"renesas", "Renesas Design Vietnam"),
    (r"marvell", "Marvell Vietnam"),
    (r"axon", "Axon Enterprise Vietnam"),
    (r"home credit", "Home Credit Vietnam"),
    (r"fe credit", "FE Credit"),
    (r"manulife", "Manulife Vietnam"),
    (r"prudential", "Prudential Vietnam"),
    (r"one mount", "One Mount Group"),
    (r"vingroup|vinbigdata|vinai|vinhomes|vinfast|vinsmart", "Vingroup / VinTech"),
    (r"sotatek", "SotaTek"),
    (r"rikkeisoft", "Rikkeisoft"),
    (r"ntq solution", "NTQ Solution"),
    (r"vmo holdings", "VMO Holdings"),
    (r"amela", "Amela Technology"),
]

# Keywords for backfilling skills from job title when Ky_Nang is 'Chưa cập nhật' or empty
TITLE_SKILL_PATTERNS = [
    (r"\bpython\b", "python"),
    (r"\bjava\b(?!script)", "java"),
    (r"\bjavascript\b|\bjs\b", "javascript"),
    (r"\btypescript\b", "typescript"),
    (r"\breact\s*native\b", "react native"),
    (r"\breact(?:\.?js)?\b", "react"),
    (r"\bangular\b", "angular"),
    (r"\bvue(?:\.?js)?\b", "vue.js"),
    (r"\bnext\.?js\b", "next.js"),
    (r"\bnode\.?js\b", "node.js"),
    (r"\bphp\b", "php"),
    (r"\blaravel\b", "laravel"),
    (r"\bc#|\b\.net\b|\bdotnet\b", ".net"),
    (r"\bc\+\+", "c++"),
    (r"\bgolang\b|\bgo\s+dev", "golang"),
    (r"\bflutter\b", "flutter"),
    (r"\bios\b|\bswift\b", "ios"),
    (r"\bandroid\b|\bkotlin\b", "android"),
    (r"\bspring\s*boot\b|\bspring\b", "spring boot"),
    (r"\bfastapi\b", "fastapi"),
    (r"\bdjango\b", "django"),
    (r"\bsql\b|\bmysql\b|\bpostgresql\b", "sql"),
    (r"\boracle\b", "oracle"),
    (r"\bsap\b", "sap"),
    (r"\berp\b", "erp"),
    (r"\baws\b", "aws"),
    (r"\bazure\b", "azure"),
    (r"\bgcp\b|\bgoogle\s*cloud\b", "google cloud platform"),
    (r"\bdocker\b", "docker"),
    (r"\bkubernetes\b|\bk8s\b", "kubernetes"),
    (r"\bdevops\b|\bdevsecops\b", "devops"),
    (r"\bci/cd\b|\bjenkins\b", "ci/cd"),
    (r"\bterraform\b", "terraform"),
    (r"\blinux\b", "linux"),
    (r"\bcloud\b", "cloud computing"),
    (r"\bspark\b", "apache spark"),
    (r"\bkafka\b", "kafka"),
    (r"\bairflow\b", "apache airflow"),
    (r"\betl\b|\belt\b", "etl"),
    (r"\bpower\s*bi\b", "power bi"),
    (r"\btableau\b", "tableau"),
    (r"\bdata\s*warehous|\bdwh\b", "data warehousing"),
    (r"\bdata\s*engineer", "data engineering"),
    (r"\bdata\s*analy", "data analysis"),
    (r"\bdata\s*scien", "data science"),
    (r"\bbusiness\s*intelligence\b|\bbi\b", "business intelligence"),
    (r"\bllm\b|\bgenai\b|\bgenerative\s*ai\b", "generative ai"),
    (r"\bagentic\s*ai\b|\bai\s*agent", "agentic ai"),
    (r"\bmachine\s*learning\b|\bml\b", "machine learning"),
    (r"\bdeep\s*learning\b", "deep learning"),
    (r"\bpytorch\b", "pytorch"),
    (r"\btensorflow\b", "tensorflow"),
    (r"\bnlp\b", "nlp"),
    (r"\bcomputer\s*vision\b", "computer vision"),
    (r"\bai\b|\bartificial\s*intelligence\b|\btrí\s*tuệ\s*nhân\s*tạo\b", "artificial intelligence"),
    (r"\bbusiness\s*analyst\b|\bba\b|\bphân\s*tích\s*nghiệp\s*vụ\b", "business analysis"),
    (r"\bproduct\s*owner\b|\bproduct\s*manager\b", "product management"),
    (r"\bproject\s*manager\b|\bquản\s*lý\s*dự\s*án\b", "project management"),
    (r"\bscrum\b|\bagile\b", "agile"),
    (r"\btester\b|\bqa\b|\bqc\b|\bkiểm\s*thử\b", "software testing"),
    (r"\bcyber\s*security\b|\bsecurity\b|\ban\s*ninh\s*mạng\b|\bbảo\s*mật\b", "cybersecurity"),
    (r"\bembedded\b|\bnhúng\b|\bfirmware\b", "embedded systems"),
    (r"\bnetwork\b|\bmạng\b", "networking"),
    (r"\bsystem\s*(?:admin|engineer)|\bquản\s*trị\s*hệ\s*thống\b", "system administration"),
    (r"\bui/ux\b|\bux/ui\b|\bfigma\b", "ui/ux design"),
    (r"\bsalesforce\b", "salesforce"),
    (r"\bblockchain\b|\bweb3\b", "blockchain"),
]


def normalize_company(raw_name: str) -> str:
    if pd.isna(raw_name) or not str(raw_name).strip():
        return ""
    name = re.sub(r"\s+", " ", str(raw_name).strip())
    low = name.lower()
    for pat in HEADHUNTER_PATTERNS:
        if pat in low:
            return ""
    for pat, canon in COMPANY_CANONICAL_RULES:
        if re.search(pat, low):
            return canon
    return name


def parse_and_clean_vn_skills(raw_skills: str, title: str) -> Tuple[List[str], bool]:
    """Returns (cleaned_canonical_skills, was_backfilled_from_title)."""
    skills: Set[str] = set()
    if pd.notna(raw_skills) and isinstance(raw_skills, str):
        for tok in raw_skills.replace(";", ",").split(","):
            t = re.sub(r"\s+", " ", tok.strip().lower())
            if not t or t in JUNK_SKILLS:
                continue
            t = SKILL_ALIAS_MAP.get(t, t)
            if t not in JUNK_SKILLS and len(t) >= 2:
                skills.add(t)

    backfilled = False
    if not skills and pd.notna(title):
        t_low = str(title).lower()
        for pat, canon in TITLE_SKILL_PATTERNS:
            if re.search(pat, t_low):
                skills.add(canon)
        if skills:
            backfilled = True

    return sorted(skills), backfilled


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write JSON to a temp file in the same directory and atomically replace target."""
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _normalize_db_rows_to_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert PostgreSQL/SQLite job records into the canonical DataFrame schema."""
    if not rows:
        return pd.DataFrame(columns=["Nganh_Nghe", "Cong_Ty", "Ky_Nang", "Tieu_De"])

    classifier = None
    normalized = []
    for row in rows:
        title = str(row.get("title") or "").strip()
        company = str(row.get("company_name") or "").strip()
        raw_skills = row.get("skills")
        if isinstance(raw_skills, list):
            skills_str = ", ".join(str(s).strip() for s in raw_skills if str(s).strip())
        else:
            skills_str = str(raw_skills or "").strip()

        role = str(row.get("role_category") or "").strip().lower()
        if role not in IT_ROLES:
            if classifier is None:
                from crawler.models.role_matcher import RoleClassifier
                classifier = RoleClassifier()
            skill_tokens = [s.strip() for s in skills_str.replace(";", ",").split(",") if s.strip()]
            inferred = classifier.classify(title, skill_tokens)
            if inferred:
                role = inferred.lower()

        normalized.append(
            {
                "Nganh_Nghe": role,
                "Cong_Ty": company,
                "Ky_Nang": skills_str,
                "Tieu_De": title,
            }
        )
    return pd.DataFrame(normalized)


def load_jobs_dataframe(
    source: str = "csv",
    vn_csv: str = DEFAULT_VN_CSV,
    pg_config: Optional[Dict[str, Any]] = None,
    sqlite_path: Optional[str] = None,
    active_only: bool = True,
) -> pd.DataFrame:
    """Load crawled jobs from CSV, PostgreSQL (pgvector), or SQLite."""
    if source == "csv":
        return pd.read_csv(vn_csv)

    if source == "postgres":
        import psycopg

        cfg = pg_config or {}
        host = cfg.get("host", os.getenv("PG_HOST", "localhost"))
        port = int(cfg.get("port", os.getenv("PG_PORT", "5432")))
        dbname = cfg.get("dbname", os.getenv("PG_DB", "crawljd"))
        user = cfg.get("user", os.getenv("PG_USER", "crawljd"))
        password = cfg.get("password", os.getenv("PG_PASSWORD", "crawljd_secret"))
        conn_info = f"host={host} port={port} dbname={dbname} user={user} password={password}"

        where_sql = "WHERE COALESCE(is_closed, 0) = 0" if active_only else ""
        sql = f"""
            SELECT role_category, company_name, skills, title
            FROM jobs
            {where_sql};
        """
        with psycopg.connect(conn_info) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        return _normalize_db_rows_to_df(rows)

    if source == "sqlite":
        if not sqlite_path:
            raise ValueError("sqlite_path is required when source='sqlite'")
        where_sql = "WHERE COALESCE(is_closed, 0) = 0" if active_only else ""
        sql = f"SELECT role_category, company_name, skills, title FROM jobs {where_sql};"
        with sqlite3.connect(sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(sql).fetchall()]
        return _normalize_db_rows_to_df(rows)

    raise ValueError(f"Unsupported graph source: {source!r}")


def build_vn_market_graph(
    vn_csv: str = DEFAULT_VN_CSV,
    ckpt_path: str = DEFAULT_CKPT,
    graph_out: str = DEFAULT_GRAPH_OUT,
    case_out: Optional[str] = DEFAULT_CASE_OUT,
    min_skill_jobs: int = 20,
    min_company_jobs: int = 5,
    min_cybersecurity_skills: int = 5,
    source: str = "csv",
    pg_config: Optional[Dict[str, Any]] = None,
    sqlite_path: Optional[str] = None,
    active_only: bool = True,
    jobs_df: Optional[pd.DataFrame] = None,
):
    print("=" * 72)
    print(f"BUILDING CLEAN VN IT MARKET ECOSYSTEM GRAPH (source={source})")
    print("=" * 72)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    jth_skills: List[str] = ckpt["skill_names"]
    jth_roles: List[str] = ckpt["role_names"]
    jth_skill_emb: np.ndarray = ckpt["skill_gnn_emb"]
    jth_role_emb: np.ndarray = ckpt["role_gnn_emb"]
    jth_skill2idx = {s: i for i, s in enumerate(jth_skills)}
    jth_role2idx = {r: i for i, r in enumerate(jth_roles)}

    # Normalize JTH GNN embeddings
    jth_skill_norm = jth_skill_emb / np.clip(
        np.linalg.norm(jth_skill_emb, axis=1, keepdims=True), 1e-8, None
    )
    jth_role_norm = jth_role_emb / np.clip(
        np.linalg.norm(jth_role_emb, axis=1, keepdims=True), 1e-8, None
    )

    # Restore trained inductive skill projection head
    embed_model_name = meta.get("embed_model", "BAAI/bge-m3")
    state_dict = ckpt["state_dict"]
    text_dim = state_dict["skill_text"].shape[1]
    model = TextInitRelationLightGCN(
        num_users=meta["num_users"],
        num_jobs=meta["num_jobs"],
        skill_text_emb=np.zeros((meta["num_skills"], text_dim), dtype=np.float32),
        role_text_emb=np.zeros((meta["num_roles"], text_dim), dtype=np.float32),
        embed_dim=ckpt["embed_dim"],
        num_layers=ckpt["num_layers"],
    )
    model.load_state_dict(state_dict)
    model.eval()

    # 1. Load & filter VN crawled jobs
    df = (
        jobs_df.copy()
        if jobs_df is not None
        else load_jobs_dataframe(
            source=source,
            vn_csv=vn_csv,
            pg_config=pg_config,
            sqlite_path=sqlite_path,
            active_only=active_only,
        )
    )
    raw_total = len(df)
    df_it = df[df["Nganh_Nghe"].isin(IT_ROLES)].copy()
    it_total = len(df_it)

    # Normalize companies & filter headhunters
    df_it["clean_company"] = df_it["Cong_Ty"].apply(normalize_company)
    headhunter_dropped = int((df_it["clean_company"] == "").sum())
    df_it_clean = df_it[df_it["clean_company"] != ""].copy()
    if len(df_it_clean) == 0:
        raise ValueError(
            f"No clean IT jobs found from source='{source}' (raw={raw_total}, it={it_total}). "
            "Skipping graph overwrite to preserve the existing artifact."
        )

    # Parse & backfill skills
    parsed_skills = []
    backfill_count = 0
    for _, row in df_it_clean.iterrows():
        sks, bf = parse_and_clean_vn_skills(row["Ky_Nang"], row["Tieu_De"])
        parsed_skills.append(sks)
        if bf:
            backfill_count += 1
    df_it_clean["clean_skills"] = parsed_skills
    jobs_with_any_skill = int((df_it_clean["clean_skills"].apply(len) > 0).sum())

    print(
        f"[1/5] Cleaned VN dataset: raw={raw_total:,} -> IT={it_total:,} "
        f"-> non-headhunter={len(df_it_clean):,} (dropped {headhunter_dropped} headhunter posts)"
    )
    print(
        f"      Unique clean IT companies: {df_it_clean['clean_company'].nunique():,} | "
        f"Backfilled from title: {backfill_count:,} | "
        f"IT jobs with >=1 clean skill: {jobs_with_any_skill:,}/{len(df_it_clean):,} "
        f"({jobs_with_any_skill/len(df_it_clean)*100:.1f}%)"
    )

    # 2. Gather VN skill vocabulary & stats
    skill_job_counts: Counter = Counter()
    skill_role_counts: Dict[str, Counter] = defaultdict(Counter)
    for _, row in df_it_clean.iterrows():
        role = row["Nganh_Nghe"]
        for s in row["clean_skills"]:
            skill_job_counts[s] += 1
            skill_role_counts[s][role] += 1

    vn_skills = sorted(skill_job_counts.keys())
    exact_jth_skills = [s for s in vn_skills if s in jth_skill2idx]
    oov_vn_skills = [s for s in vn_skills if s not in jth_skill2idx]

    # Measure coverage before vs after inductive BGE-M3 projection
    exact_skill_mentions = sum(skill_job_counts[s] for s in exact_jth_skills)
    total_skill_mentions = sum(skill_job_counts.values())
    jobs_exact_jth = sum(
        1 for sks in df_it_clean["clean_skills"] if any(s in jth_skill2idx for s in sks)
    )
    print(
        f"[2/5] VN Skill Alignment: unique={len(vn_skills):,} "
        f"(exact JTH={len(exact_jth_skills):,}, unseen/2026/VN={len(oov_vn_skills):,})"
    )
    print(
        f"      Exact JTH mention coverage: {exact_skill_mentions}/{total_skill_mentions} "
        f"({exact_skill_mentions/max(total_skill_mentions,1)*100:.1f}%) | "
        f"Jobs with >=1 exact JTH skill: {jobs_exact_jth}/{len(df_it_clean)} "
        f"({jobs_exact_jth/len(df_it_clean)*100:.1f}%)"
    )

    # 3. Inductively place unseen/2026/VN skills into the SAME propagated 64-d GNN space via BGE-M3!
    #    Combines BGE-M3 top-k soft-anchor attention over propagated JTH skills with Layer-0 projection
    #    so OOV skills (LLM, Generative AI, Agentic AI) align seamlessly with K-hop propagated JTH nodes.
    # JTH frozen BGE-M3 matrix from checkpoint (1056, 1024)
    jth_bge = state_dict["skill_text"].cpu().numpy().astype(np.float32)
    jth_bge = jth_bge / np.clip(np.linalg.norm(jth_bge, axis=1, keepdims=True), 1e-8, None)

    vn_skill_emb: Dict[str, np.ndarray] = {}
    vn_skill_bge: Dict[str, np.ndarray] = {}
    for s in exact_jth_skills:
        idx = jth_skill2idx[s]
        vn_skill_emb[s] = jth_skill_norm[idx]
        vn_skill_bge[s] = jth_bge[idx]

    st_model = None
    if oov_vn_skills:
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"[3/5] Encoding {len(oov_vn_skills):,} unseen 2026/VN skills inductively via '{embed_model_name}'..."
        )
        st_model = SentenceTransformer(embed_model_name, device=device)
        prompts = [f"Technical skill or software tool: {s}" for s in oov_vn_skills]
        bge_oov = st_model.encode(
            prompts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Soft-anchor attention over top-5 semantically closest JTH skills in propagated GNN space
        sim_oov_jth = bge_oov @ jth_bge.T  # (N_oov, 1056)
        top_k_anchor = 5
        temp_anchor = 0.05
        gnn_oov_prop = np.zeros((len(oov_vn_skills), ckpt["embed_dim"]), dtype=np.float32)
        for i in range(len(oov_vn_skills)):
            top_idx = np.argpartition(sim_oov_jth[i], -top_k_anchor)[-top_k_anchor:]
            logits = (sim_oov_jth[i, top_idx] - sim_oov_jth[i, top_idx].max()) / temp_anchor
            w = np.exp(logits)
            w /= w.sum()
            v = (jth_skill_norm[top_idx] * w[:, None]).sum(axis=0)
            gnn_oov_prop[i] = v / max(float(np.linalg.norm(v)), 1e-8)

        # Blend 80% propagated soft-anchor + 20% direct Layer-0 projection
        gnn_oov_l0 = model.encode_unseen_skills(bge_oov)
        gnn_oov = 0.8 * gnn_oov_prop + 0.2 * gnn_oov_l0
        gnn_oov = gnn_oov / np.clip(np.linalg.norm(gnn_oov, axis=1, keepdims=True), 1e-8, None)

        for s, vec, bvec in zip(oov_vn_skills, gnn_oov, bge_oov):
            vn_skill_emb[s] = vec
            vn_skill_bge[s] = bvec
        print(
            f"      Inductive coverage after BGE-M3->GNN projection: "
            f"{jobs_with_any_skill}/{len(df_it_clean)} ({jobs_with_any_skill/len(df_it_clean)*100:.1f}%) of VN IT jobs!"
        )

    # Build TextInit-GNN Domain Prototypes (LightGCN 64-d seed prototypes + BGE-M3 semantic prototypes)
    if st_model is None:
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        st_model = SentenceTransformer(embed_model_name, device=device)

    dom_bge_prompts = [DOMAIN_PROTOTYPES[d]["bge_prompt"] for d in DOMAIN_ORDER]
    dom_bge_mat = st_model.encode(
        dom_bge_prompts,
        batch_size=8,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dom_gnn_list = []
    for d in DOMAIN_ORDER:
        seed_vecs = [
            jth_skill_norm[jth_skill2idx[s]]
            for s in DOMAIN_PROTOTYPES[d]["gnn_seeds"]
            if s in jth_skill2idx
        ]
        v = np.mean(seed_vecs, axis=0)
        dom_gnn_list.append(v / max(float(np.linalg.norm(v)), 1e-8))
    dom_gnn_mat = np.vstack(dom_gnn_list).astype(np.float32)

    def _zscore(arr: np.ndarray) -> np.ndarray:
        std = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (std if std > 1e-6 else 1.0)

    def classify_skill_domain(skill_name: str, role_counts_map: Counter) -> str:
        gnn_z = _zscore(dom_gnn_mat @ vn_skill_emb[skill_name])
        bge_z = _zscore(dom_bge_mat @ vn_skill_bge[skill_name])
        tot_r = max(1, sum(role_counts_map.values()))
        role_shares = np.array(
            [
                sum(role_counts_map.get(r, 0) for r in DOMAIN_PROTOTYPES[d]["mapped_roles"]) / tot_r
                for d in DOMAIN_ORDER
            ],
            dtype=np.float32,
        )
        role_z = _zscore(role_shares)
        fused = 0.35 * gnn_z + 0.35 * bge_z + 0.30 * role_z
        return DOMAIN_ORDER[int(np.argmax(fused))]

    def classify_company_domain(comp_vec: np.ndarray, role_counts_map: Counter) -> str:
        dom_counts = [
            sum(role_counts_map.get(r, 0) for r in DOMAIN_PROTOTYPES[d]["mapped_roles"])
            for d in DOMAIN_ORDER
        ]
        max_cnt = max(dom_counts)
        tied_indices = [i for i, c in enumerate(dom_counts) if c == max_cnt]
        if len(tied_indices) == 1:
            return DOMAIN_ORDER[tied_indices[0]]
        # Tie-breaker: use 64-d LightGCN talent vector similarity among tied domains
        gnn_scores = dom_gnn_mat @ comp_vec
        best_idx = max(tied_indices, key=lambda idx: float(gnn_scores[idx]))
        return DOMAIN_ORDER[best_idx]

    # Build VN role 64-d anchor embeddings
    vn_role_emb: Dict[str, np.ndarray] = {}
    for vr, anchors in VN_TO_JTH_ROLE_ANCHORS.items():
        vecs = [jth_role_norm[jth_role2idx[a]] for a in anchors if a in jth_role2idx]
        v = np.mean(vecs, axis=0)
        vn_role_emb[vr] = v / max(float(np.linalg.norm(v)), 1e-8)

    # 4. Compute Skill Bridges & Cross-Role Bridge Skills on active VN IT skills
    core_vn_skills = [s for s, c in skill_job_counts.most_common() if c >= min_skill_jobs]
    # Ensure Cybersecurity domain keeps at least `min_cybersecurity_skills` top skills (>= 10 jobs)
    if min_cybersecurity_skills > 0:
        core_set = set(core_vn_skills)
        sec_candidates = [
            s
            for s, c in skill_job_counts.most_common()
            if c >= 10 and any(kw in s for kw in CYBERSECURITY_KEYWORDS)
        ]
        for s in sec_candidates[:min_cybersecurity_skills]:
            if s not in core_set:
                core_vn_skills.append(s)
                core_set.add(s)
    core_mat = np.vstack([vn_skill_emb[s] for s in core_vn_skills])
    core_sim = core_mat @ core_mat.T
    np.fill_diagonal(core_sim, -2.0)

    # Cluster core VN skills into tech ecosystems
    n_skill_clusters = min(6, max(2, len(core_vn_skills) // 10))
    sk_km = KMeans(n_clusters=n_skill_clusters, random_state=42, n_init=10)
    sk_cluster_ids = sk_km.fit_predict(core_mat)

    # Cross-Role Entropy for each core skill
    cross_role_bridges = []
    skill_nodes = []
    for i, s in enumerate(core_vn_skills):
        rc = skill_role_counts[s]
        tot = sum(rc.values())
        probs = [cnt / tot for cnt in rc.values() if cnt > 0]
        entropy = -sum(p * math.log2(p) for p in probs)
        dom_role = rc.most_common(1)[0][0]
        entry = {
            "id": f"skill:{s}",
            "name": s,
            "type": "skill",
            "job_count": int(skill_job_counts[s]),
            "source": "jth_direct" if s in jth_skill2idx else "bge_m3_inductive",
            "dominant_role": dom_role,
            "domain": classify_skill_domain(s, rc),
            "role_distribution": dict(rc),
            "role_entropy": round(float(entropy), 3),
            "cluster": int(sk_cluster_ids[i]),
            "x": 0.0,
            "y": 0.0,
        }
        skill_nodes.append(entry)
        if skill_job_counts[s] >= 25:
            cross_role_bridges.append(
                {
                    "skill": s,
                    "job_count": int(skill_job_counts[s]),
                    "role_entropy": round(float(entropy), 3),
                    "role_distribution": dict(rc),
                }
            )
    cross_role_bridges.sort(key=lambda x: (-x["role_entropy"], -x["job_count"]))

    # Skill Bridge edges (top-3 GNN neighbors per core skill with sim >= 0.55)
    skill_bridge_edges = []
    seen_pairs = set()
    for i, s in enumerate(core_vn_skills):
        top_nbrs = np.argsort(core_sim[i])[::-1][:3]
        for ni in top_nbrs:
            sim_val = float(core_sim[i, ni])
            if sim_val < 0.55:
                continue
            t = core_vn_skills[int(ni)]
            key = tuple(sorted([s, t]))
            if key not in seen_pairs:
                seen_pairs.add(key)
                skill_bridge_edges.append(
                    {
                        "source": f"skill:{s}",
                        "target": f"skill:{t}",
                        "type": "gnn_skill_bridge",
                        "weight": round(sim_val, 4),
                    }
                )

    # Spotlight Skill Bridges (including OOV 2026 skills!)
    spotlight_queries = [
        "python",
        "fastapi",
        "pytorch",
        "generative ai",
        "llm",
        "docker",
        "kubernetes",
        "apache spark",
        "react",
        "spring boot",
        "business analysis",
    ]
    core_name2i = {s: i for i, s in enumerate(core_vn_skills)}
    vn_skill_bridges_spotlight = {}
    for q in spotlight_queries:
        if q not in vn_skill_emb:
            continue
        qvec = vn_skill_emb[q]
        sims = core_mat @ qvec
        if q in core_name2i:
            sims[core_name2i[q]] = -2.0
        top5 = np.argsort(sims)[::-1][:5]
        vn_skill_bridges_spotlight[q] = {
            "source_mode": "jth_direct" if q in jth_skill2idx else "bge_m3_inductive_oov",
            "vn_job_count": int(skill_job_counts.get(q, 0)),
            "top_bridges": [
                {
                    "skill": core_vn_skills[int(idx)],
                    "gnn_similarity": round(float(sims[int(idx)]), 4),
                    "vn_job_count": int(skill_job_counts[core_vn_skills[int(idx)]]),
                }
                for idx in top5
            ],
        }

    # 5. Project VN IT Companies into 64-d GNN Talent Space & Cluster!
    print("[4/5] Projecting VN IT companies into 64-d GNN Talent Space & clustering...")
    comp_counts = df_it_clean["clean_company"].value_counts()
    active_companies = [c for c, cnt in comp_counts.items() if cnt >= min_company_jobs]

    # VN skill IDF weights for company pooling
    vn_sk_idf = {s: 1.0 / math.log1p(cnt) for s, cnt in skill_job_counts.items()}

    comp_vecs = []
    comp_meta = []
    company_skill_edges = []
    company_role_edges = []

    for comp in active_companies:
        sub = df_it_clean[df_it_clean["clean_company"] == comp]
        c_sk_counter: Counter = Counter()
        c_ro_counter: Counter = Counter()
        for _, r in sub.iterrows():
            c_ro_counter[r["Nganh_Nghe"]] += 1
            for s in r["clean_skills"]:
                c_sk_counter[s] += 1

        # Weighted skill vector + role vector in 64-d GNN space
        v_sk = np.zeros(ckpt["embed_dim"], dtype=np.float32)
        w_sum = 0.0
        for s, cnt in c_sk_counter.items():
            if s in vn_skill_emb:
                w = cnt * vn_sk_idf.get(s, 1.0)
                v_sk += w * vn_skill_emb[s]
                w_sum += w
        if w_sum > 0:
            v_sk /= w_sum

        v_ro = np.zeros(ckpt["embed_dim"], dtype=np.float32)
        r_sum = 0.0
        for ro, cnt in c_ro_counter.items():
            if ro in vn_role_emb:
                v_ro += cnt * vn_role_emb[ro]
                r_sum += cnt
        if r_sum > 0:
            v_ro /= r_sum

        # Skip companies that have zero parsed skills across all postings to avoid empty noise clusters
        if w_sum == 0:
            continue

        v_comp = 0.75 * v_sk + 0.25 * v_ro
        norm = float(np.linalg.norm(v_comp))
        if norm > 1e-8:
            v_comp /= norm

        comp_vecs.append(v_comp)
        top_skills = [s for s, _ in c_sk_counter.most_common(6)]
        dom_role = c_ro_counter.most_common(1)[0][0]
        comp_meta.append(
            {
                "id": f"company:{comp}",
                "name": comp,
                "type": "company",
                "job_count": int(len(sub)),
                "dominant_role": dom_role,
                "domain": classify_company_domain(v_comp, c_ro_counter),
                "role_distribution": dict(c_ro_counter),
                "top_skills": top_skills,
            }
        )
        for s, cnt in c_sk_counter.most_common(5):
            if s in core_name2i:
                company_skill_edges.append(
                    {
                        "source": f"company:{comp}",
                        "target": f"skill:{s}",
                        "type": "hires_skill",
                        "weight": int(cnt),
                    }
                )
        for ro, cnt in c_ro_counter.items():
            company_role_edges.append(
                {
                    "source": f"company:{comp}",
                    "target": f"role:{ro}",
                    "type": "hires_role",
                    "weight": int(cnt),
                }
            )

    # Skill-first 2D projection so company blobs never distort 64-d GNN skill geometry,
    # followed by Soft-Anchor Attention to place companies into the EXACT same 2D coordinate space.
    n_sk = len(skill_nodes)
    if n_sk >= 12:
        perp = float(min(15, max(5, (n_sk - 1) // 5)))
        sk_2d = TSNE(
            n_components=2,
            metric="cosine",
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=42,
        ).fit_transform(core_mat)
    elif n_sk >= 2:
        sk_2d = PCA(n_components=2, random_state=42).fit_transform(core_mat)
    else:
        sk_2d = np.zeros((n_sk, 2), dtype=np.float32)

    # Center & normalize skill 2D coordinates to [-0.65, 0.65]
    if n_sk > 0:
        sk_2d = sk_2d - sk_2d.mean(axis=0, keepdims=True)
        max_abs = float(np.max(np.abs(sk_2d)))
        if max_abs > 1e-8:
            sk_2d = (sk_2d / max_abs) * 0.65

    for i in range(n_sk):
        skill_nodes[i]["x"] = round(float(sk_2d[i, 0]), 4)
        skill_nodes[i]["y"] = round(float(sk_2d[i, 1]), 4)

    clusters_summary: Dict[int, Dict] = {}
    top_competitor_pairs: List[Dict[str, Any]] = []

    if comp_vecs:
        comp_mat = np.vstack(comp_vecs)
        n_comp_clusters = max(1, min(5, len(comp_vecs), max(2, len(comp_vecs) // 10)))
        if n_comp_clusters > 1:
            comp_km = KMeans(n_clusters=n_comp_clusters, random_state=42, n_init=10)
            comp_cluster_ids = comp_km.fit_predict(comp_mat)
        else:
            comp_cluster_ids = np.zeros(len(comp_vecs), dtype=int)

        # Project companies into the same 2D Skill Space via top-5 64-d GNN soft-anchor attention
        sim_comp_sk = comp_mat @ core_mat.T  # (N_comp, N_skill)
        top_k_comp = min(5, n_sk)
        temp_comp = 0.06
        rng_comp = np.random.default_rng(42)
        comp_2d = np.zeros((len(comp_mat), 2), dtype=np.float32)
        for i in range(len(comp_mat)):
            if top_k_comp > 0:
                top_idx = np.argpartition(sim_comp_sk[i], -top_k_comp)[-top_k_comp:]
                logits = (sim_comp_sk[i, top_idx] - sim_comp_sk[i, top_idx].max()) / temp_comp
                w = np.exp(logits)
                w /= w.sum()
                pos = (sk_2d[top_idx] * w[:, None]).sum(axis=0)
            else:
                pos = np.zeros(2, dtype=np.float32)
            # Tiny deterministic spread so companies with identical stacks don't stack on 1 pixel
            comp_2d[i] = pos + rng_comp.normal(0.0, 0.015, size=2)

        for cid in range(n_comp_clusters):
            idxs = [i for i, c in enumerate(comp_cluster_ids) if c == cid]
            c_sk_agg = Counter()
            c_ro_agg = Counter()
            members = []
            for i in idxs:
                comp_meta[i]["cluster"] = int(cid)
                comp_meta[i]["x"] = round(float(comp_2d[i, 0]), 4)
                comp_meta[i]["y"] = round(float(comp_2d[i, 1]), 4)
                members.append((comp_meta[i]["name"], comp_meta[i]["job_count"]))
                for s in comp_meta[i]["top_skills"]:
                    c_sk_agg[s] += 1
                for ro, cnt in comp_meta[i]["role_distribution"].items():
                    c_ro_agg[ro] += cnt
            members.sort(key=lambda x: -x[1])
            clusters_summary[cid] = {
                "cluster_id": int(cid),
                "num_companies": len(idxs),
                "top_roles": [r for r, _ in c_ro_agg.most_common(3)],
                "signature_skills": [s for s, _ in c_sk_agg.most_common(8)],
                "top_companies": [{"company": m[0], "jobs": m[1]} for m in members[:6]],
            }

        # Closest talent-competing company pairs (top-15 pairs among top-30 hiring companies)
        top30_n = min(30, len(comp_meta))
        top30_sim = comp_mat[:top30_n] @ comp_mat[:top30_n].T
        np.fill_diagonal(top30_sim, -2.0)
        comp_pairs = []
        for i in range(top30_n):
            for j in range(i + 1, top30_n):
                comp_pairs.append(
                    (
                        float(top30_sim[i, j]),
                        comp_meta[i]["name"],
                        comp_meta[j]["name"],
                        list(set(comp_meta[i]["top_skills"]) & set(comp_meta[j]["top_skills"])),
                    )
                )
        comp_pairs.sort(key=lambda x: -x[0])
        top_competitor_pairs = [
            {
                "company_a": a,
                "company_b": b,
                "gnn_talent_similarity": round(sim, 4),
                "shared_top_skills": shared,
            }
            for sim, a, b, shared in comp_pairs[:12]
        ]

    # Role nodes
    role_counts = df_it_clean["Nganh_Nghe"].value_counts().to_dict()
    role_to_domain = {
        r: d for d in DOMAIN_ORDER for r in DOMAIN_PROTOTYPES[d]["mapped_roles"]
    }
    role_nodes = [
        {
            "id": f"role:{r}",
            "name": r,
            "type": "role",
            "job_count": int(role_counts.get(r, 0)),
            "domain": role_to_domain.get(r, "software"),
        }
        for r in sorted(IT_ROLES)
    ]

    # 6. Export artifacts
    print("[5/5] Exporting VN Market Graph JSON & Pillar 3 Case Study...")
    graph_payload = {
        "summary": {
            "raw_crawled_jobs": raw_total,
            "it_jobs_total": it_total,
            "it_jobs_clean": int(len(df_it_clean)),
            "headhunter_jobs_filtered": headhunter_dropped,
            "skills_backfilled_from_title": backfill_count,
            "it_jobs_with_skills_after_clean": jobs_with_any_skill,
            "it_jobs_with_skills_pct": round(jobs_with_any_skill / len(df_it_clean) * 100, 2),
            "exact_jth_skill_jobs_pct": round(jobs_exact_jth / len(df_it_clean) * 100, 2),
            "num_role_nodes": len(role_nodes),
            "num_skill_nodes": len(skill_nodes),
            "num_company_nodes": len(comp_meta),
            "num_skill_bridge_edges": len(skill_bridge_edges),
            "num_company_skill_edges": len(company_skill_edges),
        },
        "nodes": role_nodes + skill_nodes + comp_meta,
        "edges": skill_bridge_edges + company_skill_edges + company_role_edges,
        "company_clusters": list(clusters_summary.values()),
    }

    case_study = {
        "data_cleaning_impact": graph_payload["summary"],
        "vn_skill_bridges_spotlight": vn_skill_bridges_spotlight,
        "top_cross_role_bridge_skills": cross_role_bridges[:12],
        "vn_company_talent_clusters": list(clusters_summary.values()),
        "top_talent_competing_company_pairs": top_competitor_pairs,
    }

    _atomic_write_json(graph_out, graph_payload)
    print(f"✓ Saved VN Market Graph to: {graph_out}")

    if case_out:
        _atomic_write_json(case_out, case_study)
        print(f"✓ Saved Pillar 3 Case Study to: {case_out}")

    return graph_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=["csv", "postgres", "sqlite"],
        default="csv",
        help="Input source for crawled jobs (csv, postgres, or sqlite)",
    )
    parser.add_argument("--vn-csv", default=DEFAULT_VN_CSV)
    parser.add_argument("--sqlite", default=None, help="SQLite DB path when --source=sqlite")
    parser.add_argument("--pg-host", default=os.getenv("PG_HOST", "localhost"))
    parser.add_argument("--pg-port", type=int, default=int(os.getenv("PG_PORT", "5432")))
    parser.add_argument("--pg-db", default=os.getenv("PG_DB", "crawljd"))
    parser.add_argument("--pg-user", default=os.getenv("PG_USER", "crawljd"))
    parser.add_argument("--pg-password", default=os.getenv("PG_PASSWORD", "crawljd_secret"))
    parser.add_argument("--include-closed", action="store_true", default=False)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--graph-out", default=DEFAULT_GRAPH_OUT)
    parser.add_argument("--case-out", default=DEFAULT_CASE_OUT)
    parser.add_argument("--min-skill-jobs", type=int, default=20)
    parser.add_argument("--min-company-jobs", type=int, default=5)
    parser.add_argument("--min-cybersecurity-skills", type=int, default=5)
    args = parser.parse_args()
    build_vn_market_graph(
        vn_csv=args.vn_csv,
        ckpt_path=args.ckpt,
        graph_out=args.graph_out,
        case_out=args.case_out,
        min_skill_jobs=args.min_skill_jobs,
        min_company_jobs=args.min_company_jobs,
        min_cybersecurity_skills=args.min_cybersecurity_skills,
        source=args.source,
        pg_config={
            "host": args.pg_host,
            "port": args.pg_port,
            "dbname": args.pg_db,
            "user": args.pg_user,
            "password": args.pg_password,
        },
        sqlite_path=args.sqlite,
        active_only=not args.include_closed,
    )
