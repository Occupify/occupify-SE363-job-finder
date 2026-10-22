# 🏛️ Occupify SE363 - System Architecture & Internal Mechanics

> **Internal Technical Documentation**  
> **Course**: SE363 – Software Engineering Project (UIT Autumn 2026–2027)  
> **Repository**: [occupify-SE363-job-finder](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder)  
> **Primary Components**: Multi-Platform Crawler, Served AI Embedder, pgvector Cosine Search, Serving REST Gateway, Kafka Event Bus.

---

## 1. High-Level Architecture Overview

Occupify implements an **Event-Driven Streaming & Served AI Architecture** complying with SE363 requirements. The pipeline decouples heavy deep learning inference from stream orchestration, stores normalized entities directly into a vectorized database, and executes real-time semantic cosine ranking combined with multi-criteria business rules.

```mermaid
flowchart TD
    subgraph S1["1. Data Ingestion & Crawling"]
        P1["VietnamWorks (REST API)"]
        P2["ITviec (HTML/DOM)"]
        P3["CareerLink (JSON-LD)"]
        P4["TimViec365 (DOM)"]
        P5["Indeed VN (Hydrated JSON)"]
        CR["crawler/run_crawler.py"]
        RD[("Redis Dedup Cache\nSISMEMBER / SADD")]
        FF{"3-Stage Freshness\n& Expiry Filter"}
        P1 & P2 & P3 & P4 & P5 --> CR
        CR <--> RD
        CR --> FF
    end

    subgraph S2["2. Dense Vector Embedding (Served AI)"]
        FMT["Signal Text Formatter\n(format_job_text)"]
        ST["SentenceTransformer\n(BAAI/bge-m3: 1024-d)"]
        AI_SVC["FastAPI Served AI\n(services/ai_service.py :8001)"]
        FF -->|Active Clean Postings| FMT
        FMT --> ST
        ST <--> AI_SVC
    end

    subgraph S3["3. Primary Database & Vector Storage"]
        PG[("PostgreSQL 16 + pgvector\n(Table: jobs)")]
        HNSW["HNSW Index\n(vector_cosine_ops)"]
        ST -->|Direct Upsert + Vector| PG
        PG --- HNSW
    end

    subgraph S4["4. Event Streaming Backbone"]
        KF[("Apache Kafka\nKRaft Topic: job-posting-stream")]
        PROD["producer/produce_jobs.py"]
        PG -.-> PROD
        PROD --> KF
    end

    subgraph S5["5. Serving & Multi-Criteria Ranking"]
        REQ["Candidate Search Query\n(skills, role, level, location, exp)"]
        Q_EMB["Query Embedder\n(embed_query)"]
        KNN["HNSW Vector Cosine Distance\n1 - (embedding <=> query_vec)"]
        PUSH["SQL Predicate Pushdown\n(job_level, locations)"]
        RANK["Multi-Criteria Scoring Engine\n(20% Skills, 30% Semantic, 30% Exp, 20% Role)"]
        API["FastAPI Serving Gateway\n(services/api_serving.py :8000)"]
        
        REQ --> API
        API --> Q_EMB
        Q_EMB --> KNN
        PG --> PUSH --> KNN
        KNN --> RANK
        RANK -->|Top-K Ranked Recommendations| API
    end
```

---

## 2. Module Deep-Dive: Crawler & Ingestion Core

### 2.1. Dual Ingestion Patterns
The crawler (`crawler/`) handles recruitment portals through two distinct mechanisms:
1. **Category Navigation Pattern** (Used for IT-dedicated portals):
   - **VietnamWorks**: Ingests directly via internal REST API (`https://ms.vietnamworks.com/job-community/v1.0/job/search`) targeting Job Function Group `5` (*Công Nghệ Thông Tin / Viễn Thông*), sorted by `approvedOn desc`.
   - **ITviec**: Scrapes 100% IT listings (`/it-jobs`) and role sub-branches (`backend-developer`, `data-engineer`, `ai-engineer`).
   - **CareerLink**: Traverses Category ID `19` (`/viec-lam/cntt-phan-mem/19?order=posted_date&sort=desc`).
   - **TimViec365**: Traverses Category code `c13v0`.
2. **Keyword Taxonomy Pattern via `roles.json`**:
   - **Indeed Vietnam**: Crawls targeted recruitment queries using parameterized search (`/jobs?q={role}&sort=date`), extracting state from hydrated JSON blobs (`window._initialData`).

### 2.2. Atomic 2-Tier Redis Deduplication Protocol
To avoid redundant network requests and duplicate database records, [`RedisDeduplicator`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/storage/redis_dedup.py) operates on composite primary keys formatted as `{source}:{original_id}` (e.g., `itviec:5323`, `vietnamworks:2090065`):

```mermaid
sequenceDiagram
    autonumber
    actor Crawler as Platform Crawler
    participant Redis as Redis Cache (occupify-redis)
    participant Web as Target Job Portal
    participant DB as PostgreSQL (pgvector)

    Crawler->>Redis: SISMEMBER crawled_job_ids "itviec:5323"
    alt Already Exists (Cache Hit)
        Redis-->>Crawler: 1 (True)
        Crawler->>Crawler: Skip detail page fetch (Zero network overhead)
    else New Job (Cache Miss)
        Redis-->>Crawler: 0 (False)
        Crawler->>Web: Fetch detail page HTML/JSON
        Web-->>Crawler: Raw payload
        Crawler->>Crawler: Parse & check freshness
        Crawler->>Redis: SADD crawled_job_ids "itviec:5323"
        Redis-->>Crawler: 1 (Atomic commit)
        Crawler->>DB: Upsert job + vector into PostgreSQL
    end
```

- **Persistence across restarts**: On crawler launch, [`sync_from_storage()`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/storage/redis_dedup.py#L87-L109) pre-populates the Redis `crawled_job_ids` set directly from PostgreSQL in chunks of 1,000 IDs.

### 2.3. 3-Stage Freshness & Inactive Postings Pipeline
[`JobFreshnessFilter`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/models/freshness.py) drops obsolete recruitment postings through 3 checks:
1. **Application Deadline Expiry**: Drops jobs where Schema.org `validThrough` or `expired_date` $< \text{now()}$.
2. **Explicit Closure Flags**: Drops postings containing closed banners (*"Đã đóng tuyển dụng"*, *"Hết hạn nộp hồ sơ"*, or Indeed `expired: true`).
3. **Outdated Posting Age**: Postings older than `--max-age-days 30` (calculated from `posted_date` against UTC now) are discarded.

### 2.4. Direct Database Ingestion (Bypassing SQLite Data Lakes)
Previously, crawled jobs passed through SQLite (`jobs.db`) as an intermediate data lake. In the updated architecture:
- [`crawler/run_crawler.py`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/run_crawler.py) instantiates [`PgVectorStorage`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/storage/pgvector_storage.py).
- Each yielded [`JobPosting`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/models/job.py) is formatted, embedded on-the-fly via [`JobEmbedder`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/embedder.py), and upserted straight into PostgreSQL in a single atomic transaction.

---

## 3. Module Deep-Dive: Dense Vector Embedder & Served AI

### 3.1. Text Signal Engineering (`format_job_text`)
Raw HTML text and JSON fields contain boilerplate (legal disclaimers, company introductions). [`format_job_text()`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/embedder.py#L8-L40) extracts and normalizes the highest-signal attributes into a structured embedding prompt:

```python
parts = []
if title := data.get("title"):           parts.append(f"Title: {title}")
if company := data.get("company_name"): parts.append(f"Company: {company}")
if skills := data.get("skills"):         parts.append(f"Skills: {skills}")
if role := data.get("role_category"):   parts.append(f"Role: {role}")
if level := data.get("job_level"):       parts.append(f"Level: {level}")
if exp := data.get("experience"):       parts.append(f"Experience: {exp}")
if loc := data.get("locations"):         parts.append(f"Location: {loc}")
if reqs := data.get("requirements_text"):
    parts.append(f"Requirements: {reqs[:400]}")
elif desc := data.get("description_text"):
    parts.append(f"Description: {desc[:400]}")
return "\n".join(parts)
```

### 3.2. Transformer Architecture (`BAAI/bge-m3`)
- **Model**: `BAAI/bge-m3` (Multi-Lingual, Multi-Functionality, Multi-Granularity).
- **Dimension**: Dense vector $\vec{v} \in \mathbb{R}^{1024}$.
- **Language Coverage**: Superior cross-lingual alignment for English and Vietnamese technical terms (e.g., mapping *"Lập trình viên Python"* to *"Python Developer"*).
- **Unit Normalization**: Embeddings are $L_2$-normalized during inference:
  $$\hat{\vec{v}} = \frac{\vec{v}}{\|\vec{v}\|_2} \quad \implies \quad \|\hat{\vec{v}}\|_2 = 1.0$$
  This allows vector similarity to be calculated via a dot product.

### 3.3. Served AI Pattern (`services/ai_service.py`)
To prevent Spark Structured Streaming cluster nodes from becoming memory-bound or bottlenecked by NLP model weights, the model is served independently via FastAPI on port `8001`:
- `POST /embed`: Accepts micro-batches of raw strings `{"texts": [...], "batch_size": 32}`, returning dense float arrays.
- `POST /embed/query`: Encodes incoming candidate queries for semantic vector search.
- `GET /health`: Exposes model loading status and vector dimensions.

---

## 4. Module Deep-Dive: Storage & Vector Cosine Similarity

### 4.1. PostgreSQL + pgvector Schema
The table `jobs` stores both relational metadata and dense vector embeddings:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id VARCHAR(128) PRIMARY KEY,
    source VARCHAR(32) NOT NULL,
    original_id VARCHAR(64) NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    company_name TEXT NOT NULL,
    company_logo TEXT,
    locations TEXT,
    salary_raw TEXT,
    salary_currency TEXT,
    salary_min REAL,
    salary_max REAL,
    salary_is_negotiable INTEGER DEFAULT 0,
    skills TEXT,
    job_level TEXT,
    employment_type TEXT,
    experience TEXT,
    role_category TEXT,
    is_closed INTEGER DEFAULT 0,
    description_text TEXT,
    description_html TEXT,
    requirements_text TEXT,
    benefits TEXT,
    posted_date TEXT,
    expired_date TEXT,
    crawled_at TEXT NOT NULL,
    embedding_text TEXT,
    embedding vector(1024),
    embedded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
```

### 4.2. HNSW Index Mechanics
PostgreSQL utilizes the **HNSW** (Hierarchical Navigable Small World) graph index:

```sql
CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw 
ON jobs USING hnsw (embedding vector_cosine_ops);
```

- **Graph Traversal**: Constructs a multi-layer graph where upper layers have long-range links for fast exploration and lower layers contain dense clusters for high precision.
- **Complexity**: Reduces $k$-Nearest Neighbors search time from exhaustive $O(N)$ scanning to logarithmic $O(\log N)$.

### 4.3. Mathematical Derivation of Cosine Similarity via `<=>`
In pgvector, the `<=>` operator computes **Cosine Distance**:
$$d_{\cos}(\vec{u}, \vec{v}) = 1 - \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \|\vec{v}\|_2}$$

Because embeddings generated by [`JobEmbedder`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/embedder.py) are unit-normalized ($\|\vec{u}\|_2 = \|\vec{v}\|_2 = 1.0$):
$$d_{\cos}(\vec{u}, \vec{v}) = 1 - (\vec{u} \cdot \vec{v}) = 1 - \cos(\theta)$$

Thus, the exact **Cosine Similarity** ($\cos(\theta) \in [0.0, 1.0]$) is computed in SQL by:
$$\text{similarity} = 1 - (\vec{u} \Leftrightarrow \vec{v})$$

### 4.4. Predicate Pushdown Filtering (`job_level`, `locations`)
To ensure searches respect user constraints without sacrificing vector speed, [`PgVectorStorage.query_knn_cosine()`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/storage/pgvector_storage.py#L255-L330) pushes filters directly into SQL:

```sql
SELECT id, source, original_id, url, title, company_name, locations, skills,
       salary_raw, salary_min, salary_max, salary_currency, experience,
       job_level, role_category, description_text, requirements_text,
       1 - (embedding <=> %(query_vector)s::vector) AS similarity
FROM jobs
WHERE embedding IS NOT NULL
  -- Level Filter: checks job_level column OR title keywords
  AND (%(level_pattern)s IS NULL OR job_level ILIKE %(level_pattern)s OR title ILIKE %(level_pattern)s)
  -- Location Filter: checks substring across locations
  AND (%(loc_pattern_0)s IS NULL OR locations ILIKE %(loc_pattern_0)s)
ORDER BY embedding <=> %(query_vector)s::vector
LIMIT %(top_k)s;
```

**Graceful Fallback**: If strict filtering returns fewer than `top_k` results, the query automatically supplements with top semantic vector matches to prevent empty results.

---

## 5. Module Deep-Dive: Multi-Criteria Dynamic Recommendation Engine

The recommendation engine in [`services/api_serving.py`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/services/api_serving.py) evaluates candidate-job compatibility across 4 weighted dimensions:

$$\text{final\_score} = (0.20 \times S_{\text{skills}}) + (0.30 \times S_{\text{semantic}}) + (0.30 \times S_{\text{exp}}) + (0.20 \times S_{\text{role}})$$

```mermaid
pie title Recommendation Scoring Weights
    "Semantic Vector Cosine (bge-m3)" : 30
    "Experience Requirement Match" : 30
    "Skills Coverage Overlap" : 20
    "Role Category Alignment" : 20
```

### 5.1. Detailed Calculation Mechanics

| Dimension | Weight | Mathematical Function | Description |
| :--- | :---: | :--- | :--- |
| **`skills_match`** | **20%** | $S_{\text{skills}} = \frac{\|C_{\text{skills}} \cap J_{\text{skills}}\|}{\|C_{\text{skills}}\|}$ | Measures the proportion of candidate skills present in the job posting. Returns `1.0` if no skills are filtered. |
| **`semantic_search`**| **30%** | $S_{\text{semantic}} = 1 - (\vec{u}_{\text{query}} \Leftrightarrow \vec{v}_{\text{job}})$ | Cosine similarity between query embedding and job embedding ($\in [0.0, 1.0]$). |
| **`experience`** | **30%** | $S_{\text{exp}} = \max\left(0.0, 1.0 - \Delta_{\text{gap}} \times 0.25\right)$ | $\Delta_{\text{gap}} = \max(0, \text{Req}_{\text{exp}} - \text{Cand}_{\text{exp}})$. Full score if candidate meets/exceeds requirement; penalized $0.25/\text{year}$ of gap. |
| **`role`** | **20%** | $S_{\text{role}} \in \{1.0, 0.2\}$ | Evaluates taxonomy alignment using [`RoleClassifier`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/models/role_matcher.py). `1.0` if candidate target role matches job category or title; `0.2` if domain mismatch. |

---

## 6. Streaming Backbone & Serving Architecture

### 6.1. Kafka Event Bus (`job-posting-stream`)
- **Mode**: Apache Kafka 3.x running in KRaft mode (zero Zookeeper dependency).
- **Producer ([`producer/produce_jobs.py`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/producer/produce_jobs.py))**:
  - Connects to `localhost:9092`.
  - Serializes jobs as UTF-8 JSON payloads with `key=job_id` to guarantee partition order.
  - Can stream from live PostgreSQL database records or curated seed samples ([`data/sample_jobs.json`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/data/sample_jobs.json)).

### 6.2. REST Serving Gateway (`services/api_serving.py`)
Provides REST API endpoints for Frontend clients and downstream services:
- **`POST /api/v1/jobs/search`**: Main recommendation endpoint executing vector retrieval + dynamic multi-criteria scoring.
- **`GET /api/v1/metrics`**: Exposes system performance metrics (Kafka lag, indexing lag, throughput) and AI quality retrieval metrics (nDCG@10, Recall@10, Ablation studies) conforming to SE363 Slide 8.
- **Interactive Swagger UI**: Accessible at `http://localhost:8000/docs`.

---

## 7. Fault Tolerance & Resilience Mechanisms

1. **Redis Cache Downtime**: If Redis is offline, [`RedisDeduplicator`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/storage/redis_dedup.py) automatically degrades to an in-memory `Set[str]` and relies on PostgreSQL unique constraints (`ON CONFLICT (id)`).
2. **PostgreSQL Network Hiccups**: Connection retry logic with `autocommit=True` and transaction safety prevents duplicate ID errors or partial batches.
3. **Graceful Crawler Interruption**: `SIGINT` (Ctrl+C) triggers state checkpoints via [`StateManager`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/crawler/storage/state_manager.py), allowing crawls to resume from the last visited page.

---
*For quick start, environment setup, and CLI sampling instructions, refer to **[`GUIDE.md`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/Occupify/occupify-SE363-job-finder/GUIDE.md)**.*
