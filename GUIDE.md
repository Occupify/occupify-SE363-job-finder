# 📖 Occupify SE363 - Quick Start & Execution Guide

This guide walks you through setting up, running, and sampling all components of the system:
1. **Multi-Platform Crawler & Redis Deduplicator**
2. **Dense Vector Embedder (`services/embedder.py`)**
3. **PostgreSQL & pgvector Cosine Distance Search Engine**
4. **Served AI Service (`services/ai_service.py`)**
5. **Serving REST Gateway & Recommendation Engine (`services/api_serving.py`)**
6. **Kafka Streaming Producer (`producer/produce_jobs.py`)**

---

## 🏗️ 1. Prerequisites & Environment Setup

### 1.1. Virtual Environment & Python Dependencies
Ensure you have Python 3.10+ (or Python 3.14). Activate your virtual environment and install the required dependencies:

```bash
# From repository root: occupify-SE363-job-finder/
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2. Configuration (`.env`)
Create your `.env` configuration file from the template:
```bash
cp .env.example .env
```
Default parameters connect to `localhost:5432` for pgvector, `localhost:6379` for Redis, and `localhost:9092` for Kafka.

---

## 🐳 2. Start Supporting Infrastructure

Start PostgreSQL (with pgvector), Redis, Kafka, and Kafka-UI via Docker or Podman:

### Using Docker Compose:
```bash
docker compose up -d
```

### Using Podman (or if containers are already created):
```bash
podman start occupify-redis crawljd-pgvector
# Optional Kafka:
podman start kafka kafka-ui
```

Verify services are running:
```bash
# Check Redis
redis-cli ping
# Output: PONG

# Check PostgreSQL + pgvector
python3 -c "import psycopg; psycopg.connect('host=localhost port=5432 user=crawljd password=crawljd_secret dbname=crawljd'); print('Postgres connected!')"
```

---

## 🕷️ 3. Running the Multi-Platform Crawler (Direct to PostgreSQL)

The crawler collects postings from Vietnam's 5 premier portals: **VietnamWorks**, **ITviec**, **CareerLink**, **TimViec365**, and **Indeed Vietnam**, applying atomic Redis deduplication, 30-day freshness filtering, and **storing directly into PostgreSQL with on-the-fly vector embeddings** (no intermediate SQLite data lake needed).

### 3.1. Crawl Jobs from Specific Portals
```bash
# Crawl latest 20 IT jobs from ITviec directly into PostgreSQL + pgvector
python -m crawler.run_crawler crawl --source itviec --limit 20

# Crawl latest 20 IT jobs from VietnamWorks directly into PostgreSQL + pgvector
python -m crawler.run_crawler crawl --source vietnamworks --limit 20

# Crawl latest 20 jobs from CareerLink
python -m crawler.run_crawler crawl --source careerlink --limit 20
```

### 3.2. Crawl by Tech Role Taxonomy
Target specific sub-domains defined in `data/mappings/roles.json` (`ai`, `data`, `software`, `devops_cloud`, `project`):
```bash
# Crawl AI roles across platforms directly into database
python -m crawler.run_crawler crawl --source all --role ai --limit 20

# Crawl DevOps & Cloud roles
python -m crawler.run_crawler crawl --source all --role devops_cloud --limit 20
```

### 3.3. View Database & Redis Cache Stats
Queries PostgreSQL and Redis directly:
```bash
python -m crawler.run_crawler stats
```

### 3.4. Export Directly from PostgreSQL
```bash
# Export from PostgreSQL to JSONL
python -m crawler.run_crawler export --format jsonl --output data/raw/all_jobs.jsonl

# Export from PostgreSQL to CSV
python -m crawler.run_crawler export --format csv --output data/raw/jobs_export.csv
```

---

## 🧠 4. Batch Embedding & Syncing to PostgreSQL (pgvector)

Generate dense vector embeddings using SentenceTransformers (`BAAI/bge-m3` - 1024 dimensions) and insert them into PostgreSQL with an HNSW cosine index (`vector_cosine_ops`):

### 4.1. Fast Seed from Included Sample Jobs (Instant Testing)
The repository includes 30 real curated job postings in `data/sample_jobs.json`:
```bash
python scripts/embed_jobs.py --json-path data/sample_jobs.json
```

### 4.2. Batch Embed from Live Crawler SQLite Database
```bash
python scripts/embed_jobs.py --db-path data/raw/jobs.db --batch-size 64
```

---

## 🔍 5. Sample & Test Semantic Cosine Search (CLI)

Perform vector cosine search (`1 - (embedding <=> query_vector)`) with optional level and location filters directly from the command line:

```bash
# Search for Python Backend roles with Level and Location filters
python scripts/search_jobs.py "Python Backend Developer" --level Senior --location "Hồ Chí Minh" --top-k 5

# Search for Big Data roles in Hanoi
python scripts/search_jobs.py "Data Engineer Spark Kafka" --location "Hà Nội" --top-k 5

# Search for AI & NLP roles
python scripts/search_jobs.py "Machine Learning Engineer PyTorch LLM" --top-k 5
```

**Sample Output:**
```text
    🔍 Top 5 Suitable Jobs for: 'Python Developer' [Filters: Level: Senior, Location: Hồ Chí Minh]     
┏━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┓
┃  #   ┃ Job ID                 ┃   Similarity ┃ Title ┃ Comp… ┃ Level ┃ Loca… ┃
┡━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━┩
│  1   │ itviec:1309            │       62.16% │ Seni… │ Sour… │ -     │ Hồ C… │
│  2   │ test:9999              │       59.98% │ Seni… │ Tech… │ Seni… │ Hồ C… │
│  3   │ itviec:5230            │       57.92% │ Seni… │ VinS… │ -     │ Hồ C… │
│  4   │ itviec:3314            │       56.82% │ Seni… │ IVC   │ -     │ Hồ C… │
│  5   │ itviec:5323            │       56.23% │ Seni… │ GON   │ -     │ Hồ C… │
└──────┴────────────────────────┴──────────────┴───────┴───────┴───────┴───────┘
```

---

## 🚀 6. Starting Microservices

The architecture follows the **Served AI Pattern** (Slide 14):

### Terminal 1: AI Embedding Service (Served AI)
FastAPI service exposing vector inference for Spark micro-batches and query requests:
```bash
uvicorn services.ai_service:app --host 0.0.0.0 --port 8001 --reload
```
- Health Check: `http://localhost:8001/health`
- Swagger Docs: `http://localhost:8001/docs`

### Terminal 2: API Serving Gateway (Recommendation Engine)
FastAPI REST API providing search, business-rule dynamic ranking, and SE363 metrics:
```bash
uvicorn services.api_serving:app --host 0.0.0.0 --port 8000 --reload
```
- Health Check: `http://localhost:8000/health`
- Swagger Docs: `http://localhost:8000/docs`

---

## 📡 7. Sampling via REST API

### 7.1. Semantic Job Search with Multi-Criteria Dynamic Scoring
The ranking algorithm balances 4 weighted criteria:
- **20% Skills Match**: Candidate skills overlap against required job skills.
- **30% Semantic Search**: Dense vector cosine similarity (`BAAI/bge-m3` embedding).
- **30% Experience Match**: Candidate years of experience vs required minimum experience.
- **20% Role Match**: Candidate target role aligned with job role taxonomy.

$$\text{final\_score} = (0.20 \times \text{skills}) + (0.30 \times \text{semantic}) + (0.30 \times \text{experience}) + (0.20 \times \text{role})$$

Execute a candidate matching request with Level & Location filters:
```bash
curl -X POST "http://localhost:8000/api/v1/jobs/search" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "u001",
    "role": "software",
    "level": "Senior",
    "location": "Hồ Chí Minh",
    "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
    "description": "Senior Backend Developer specializing in scalable microservices",
    "expected_salary": 35000000,
    "experience_years": 3.0,
    "top_k": 5
  }'
```

**Expected JSON Response:**
```json
{
  "user_id": "u001",
  "total_matches": 5,
  "query_text": "Skills: Python, FastAPI, PostgreSQL, Docker Role: software Senior Backend Developer specializing in scalable microservices",
  "target_role": "software",
  "target_level": "Senior",
  "target_locations": ["Hồ Chí Minh"],
  "scoring_weights": {
    "skills_match": 0.20,
    "semantic_search": 0.30,
    "experience": 0.30,
    "role": 0.20
  },
  "jobs": [
    {
      "job_id": "itviec:5323",
      "title": "Senior Python Backend Developer",
      "company": "GON TECH",
      "locations": "Ho Chi Minh City",
      "job_level": "Senior",
      "role_category": "software",
      "required_skills": "Python, FastAPI, Redis, Docker",
      "salary_raw": "35,000,000 - 50,000,000 VND",
      "salary_min": 35000000.0,
      "salary_max": 50000000.0,
      "experience": "3 năm",
      "skills_score": 0.75,
      "semantic_score": 0.7389,
      "experience_score": 1.0,
      "role_score": 1.0,
      "rule_score": 0.9288,
      "final_score": 0.8717,
      "final_rank": 1
    }
  ]
}
```

### 7.2. Evaluation Metrics (`GET /api/v1/metrics`)
Retrieve live metrics conforming to SE363 Slide 8:
```bash
curl -X GET "http://localhost:8000/api/v1/metrics"
```

---

## ⚡ 8. Streaming Job Postings to Kafka

Simulate real-time streaming into the `job-posting-stream` topic:

```bash
# Stream from sample jobs
python producer/produce_jobs.py --source sample --limit 10 --interval 1.0

# Stream from live crawler SQLite database
python producer/produce_jobs.py --source sqlite --limit 20 --interval 0.5
```

---

## 🧪 9. Running Automated Test Suite

Verify all components (parsers, freshness filter, Redis dedup, pgvector storage, and API endpoints):
```bash
PYTHONPATH=. pytest tests/ -v
```
