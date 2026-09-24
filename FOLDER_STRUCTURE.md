# Kiến trúc Thư mục Tinh gọn (Pragmatic Architecture) - Occupify

> **Định hướng thiết kế:** Cấu trúc được tối ưu hóa theo hướng **thực chiến, tinh gọn (pragmatic)** cho đồ án SE363. Giảm thiểu các tầng thư mục con lồng nhau không cần thiết, đặt tên theo chuẩn Python (snake_case) để tránh lỗi import module, nhưng vẫn **đảm bảo 100% các tiêu chí kiến trúc Big Data**:
> - **Kappa Architecture** (Streaming duy nhất qua Spark Structured Streaming).
> - **Served AI Pattern** (Tách AI Embedding thành API service độc lập, Spark gọi qua micro-batch).
> - **Offline Machine Learning** (Huấn luyện Learning-to-Rank / ALS đáp ứng Mục 8).
> - **API-First** (FastAPI cung cấp REST API + Swagger UI `/docs` cho Frontend tích hợp).
> - **Đầy đủ Metrics đánh giá** (nDCG@K, Recall@K, Ablation study, Kafka lag, Indexing lag).

---

## 1. Sơ đồ Cấu trúc Thư mục Tinh gọn

```text
occupify-SE363-job-finder/
├── DESCRIPTION.md              # Đặc tả yêu cầu kỹ thuật & môn học SE363
├── FOLDER_STRUCTURE.md         # Tài liệu cấu trúc thư mục tinh gọn
├── README.md                   # Hướng dẫn cài đặt và vận hành hệ thống
├── docker-compose.yml          # Container hóa Kafka, Zookeeper/KRaft, Elasticsearch
├── requirements.txt            # Thư viện Python dùng chung cho toàn bộ dự án
├── .env.example                # Cấu hình cổng, host Kafka, Elasticsearch
├── .gitignore                  # Bỏ qua git (checkpoints, __pycache__, venv, logs)
│
├── data/                       # Quản lý dữ liệu mẫu & cấu hình Database
│   ├── sample_jobs.json        # Dữ liệu tin tuyển dụng mẫu (skills, salary, exp, desc)
│   ├── sample_users.json       # Dữ liệu hồ sơ ứng viên mẫu
│   └── es_jobs_mapping.json    # Cấu hình mapping Elasticsearch (dense_vector 384 chiều)
│
├── producer/                   # [Tầng Ingestion] Giả lập Streaming đẩy vào Kafka
│   ├── produce_jobs.py         # Giả lập stream đăng tin tuyển dụng vào 'job-posting-stream'
│   ├── produce_users.py        # Giả lập stream cập nhật hồ sơ vào 'user-profile-stream'
│   └── mock_generator.py       # Helper sinh dữ liệu ngẫu nhiên hoặc đọc từ data/
│
├── services/                   # [Tầng Backend & AI Inference]
│   ├── ai_service.py           # [Served AI] FastAPI chạy Sentence-Transformers (all-MiniLM-L6-v2)
│   │                           # Expose endpoint: POST /embed (batch text -> 384-d vectors)
│   │
│   └── api_serving.py          # [Serving Layer] FastAPI cung cấp REST API cho Frontend
│                               # Expose: POST /api/v1/jobs/search, GET /api/v1/metrics
│
├── streaming/                  # [Tầng Xử lý Trung tâm] Spark Structured Streaming Core
│   ├── stream_jobs.py          # Job đọc Kafka -> gọi AI Service -> index vào Elasticsearch
│   ├── stream_users.py         # Job đọc user stream -> cập nhật trạng thái user
│   └── rules.py                # Logic tính toán rule-based (lương, kinh nghiệm)
│
├── ml_training/                # [Tầng Offline ML] Huấn luyện mô hình xếp hạng (Mục 8)
│   ├── train_ranking.py        # Train mô hình Learning-to-Rank (XGBoost/LightGBM) hoặc ALS
│   ├── evaluate_offline.py     # Đo lường nDCG, Recall offline trên tập kiểm thử
│   └── ranking_model.json      # Artifact mô hình sau khi train
│
├── evaluation/                 # [Tầng Đánh giá & Benchmark Đồ án - Slide 8]
│   ├── evaluate_ai.py          # Đo Recall@K, nDCG@K & thực hiện Ablation Study (Rule vs AI)
│   └── benchmark_system.py     # Đo Kafka lag, Indexing lag, Throughput khi scale
│
└── scripts/                    # Kịch bản tự động hóa vận hành
    ├── init_es.py              # Tạo index và cài đặt mapping vector trên Elasticsearch
    ├── create_kafka_topics.py  # Tạo các Kafka topic tự động kèm số partition
    └── run_all.bat             # Script chạy nhanh toàn bộ demo (Windows)
```

---

## 2. Mô tả Trách nhiệm của 7 Thư mục Chính

| Thư mục | Trách nhiệm chính | File trọng tâm |
| :--- | :--- | :--- |
| **`data/`** | Lưu trữ schema mapping của Elasticsearch và các file dữ liệu JSON/CSV mẫu phục vụ giả lập stream và train model. | `es_jobs_mapping.json` (dense_vector 384 dim) |
| **`producer/`** | Giả lập nguồn phát dữ liệu thời gian thực. Đẩy các bản ghi job và profile vào 2 topic Kafka với timestamp. | `produce_jobs.py`, `produce_users.py` |
| **`services/`** | Chứa 2 Web Service độc lập viết bằng FastAPI: <br>1. **`ai_service.py`**: Served AI sinh vector nhúng.<br>2. **`api_serving.py`**: Backend REST API kết nối Elasticsearch, ranking và phục vụ Frontend. | `ai_service.py`<br>`api_serving.py` |
| **`streaming/`** | Khối xử lý trung tâm bằng PySpark Structured Streaming. Xử lý micro-batch (5–10s), gọi AI Service theo batch và sink vào Elasticsearch. | `stream_jobs.py` |
| **`ml_training/`** | Đáp ứng yêu cầu Big Data cốt lõi (Mục 8 trong DESCRIPTION.md): Huấn luyện mô hình xếp hạng trên dữ liệu lịch sử để lấy model artifact. | `train_ranking.py` |
| **`evaluation/`** | Tập trung code đánh giá đáp ứng yêu cầu Slide 8: Đo **AI Quality** (nDCG@K, Recall@K, Ablation study) và **System Performance** (Kafka lag, Indexing lag, Throughput). | `evaluate_ai.py`<br>`benchmark_system.py` |
| **`scripts/`** | Tiện ích một lệnh (one-click setup): Khởi tạo ES index, tạo Kafka topics, khởi động pipeline. | `init_es.py`, `create_kafka_topics.py` |

---

## 3. Luồng Dữ liệu (End-to-End Data Flow)

```text
[producer/]
    ├── produce_jobs.py  ──> Kafka Topic: "job-posting-stream"
    └── produce_users.py ──> Kafka Topic: "user-profile-stream"
                                      │
                                      ▼
                        [streaming/stream_jobs.py]
                        (Spark Structured Streaming)
                                      │
                 (Gửi micro-batch)    ▼    (Nhận 384-d vectors)
              ┌───────────────────────────────────────────────┐
              │   [services/ai_service.py] (Served AI API)    │
              │         (Sentence-Transformers Model)         │
              └───────────────────────────────────────────────┘
                                      │
                         (Ghi kèm Dense Vectors)
                                      ▼
                        [Elasticsearch 8.x (Storage)]
                                      │
                             (kNN Vector Query)
                                      ▼
                       [services/api_serving.py]
                    (FastAPI REST Gateway + Ranker)
                                      │
                    (HTTP REST: POST /api/v1/jobs/search)
                                      ▼
                      [Frontend / Mobile Client / Postman]
```

---

## 4. Đặc tả Chuẩn API cho Frontend (`services/api_serving.py`)

Backend đóng vai trò là Search & Match Engine, cung cấp REST API chuẩn hóa kèm tài liệu Swagger trực quan tại: `http://localhost:8000/docs` (sau này có thể deploy trên domain khác).

### 4.1. API Tìm kiếm & Xếp hạng Việc làm theo Yêu cầu (`POST /api/v1/jobs/search`)
- **Mục đích:** Người dùng gửi yêu cầu tìm việc (kỹ năng, mô tả mong muốn, mức lương kỳ vọng, kinh nghiệm). Hệ thống tìm kiếm theo ngữ nghĩa và xếp hạng các công việc phù hợp nhất.
- **Request Body (Đúng Mục 3.1 DESCRIPTION.md):**
```json
{
  "user_id": "u123",
  "skills": ["Python", "Apache Spark", "Machine Learning"],
  "description": "Tìm kiếm vị trí Data Engineer hoặc ML Engineer xử lý dữ liệu lớn thời gian thực",
  "expected_salary": 2000,
  "experience_years": 2,
  "top_k": 20
}
```
- **Quy trình xử lý nội bộ:**
  1. `api_serving` gửi `skills` và `description` sang `ai_service` để lấy Vector Embedding 384 chiều.
  2. Elasticsearch thực hiện **kNN Vector Search** để lấy ra Top 50 công việc tương đồng ngữ nghĩa nhất (`semantic_score`).
  3. Lọc cứng (Hard Filter): Loại ngay các job có `salary_max < expected_salary`.
  4. Tính toán điểm xếp hạng theo công thức:
     $$\text{final\_score} = (\text{semantic\_score} \times 0.6) + (\text{salary\_match} \times 0.2) + (\text{experience\_match} \times 0.2)$$
  5. Sắp xếp giảm dần theo `final_score` và trả về danh sách Top-K.

- **Response Body (Đúng chuẩn Đầu ra Mục 3.2 DESCRIPTION.md):**
```json
{
  "user_id": "u123",
  "total_matches": 15,
  "jobs": [
    {
      "job_id": "j456",
      "title": "Data Engineer (Spark/Kafka)",
      "company": "Tech Innovations",
      "required_skills": ["Python", "Spark", "Kafka", "Elasticsearch"],
      "salary_range": [2200, 3000],
      "min_exp": 2,
      "semantic_score": 0.88,
      "rule_score": 0.95,
      "final_score": 0.908,
      "final_rank": 1
    },
    {
      "job_id": "j789",
      "title": "Machine Learning Engineer",
      "company": "AI Labs",
      "required_skills": ["Python", "PyTorch", "MLflow"],
      "salary_range": [2000, 2800],
      "min_exp": 1,
      "semantic_score": 0.84,
      "rule_score": 0.92,
      "final_score": 0.872,
      "final_rank": 2
    }
  ]
}
```

### 4.2. API Trích xuất Metrics Đánh giá (`GET /api/v1/metrics`)
- **Mục đích:** Cung cấp số liệu thời gian thực để hiển thị biểu đồ báo cáo hoặc kiểm thử hệ thống (đáp ứng Slide 8 môn SE363).
- **Response Format:**
```json
{
  "system_performance": {
    "kafka_lag_ms": 120,
    "indexing_lag_seconds": 1.4,
    "throughput_records_per_sec": 350
  },
  "ai_quality": {
    "ndcg_at_10": 0.865,
    "recall_at_10": 0.792,
    "ablation_study": {
      "rule_only_ndcg": 0.612,
      "semantic_only_ndcg": 0.745,
      "hybrid_ndcg": 0.865
    }
  }
}
```

---

## 5. Quy trình Chạy Dự án Tinh gọn

1. **Bật hạ tầng (Kafka + Elasticsearch):**
   ```bash
   docker-compose up -d
   ```
2. **Khởi tạo Index Elasticsearch & Topics Kafka:**
   ```bash
   python scripts/init_es.py
   python scripts/create_kafka_topics.py
   ```
3. **Khởi động AI Embedding Service (Cửa sổ Terminal 1):**
   ```bash
   uvicorn services.ai_service:app --port 8001 --reload
   ```
4. **Khởi động Spark Structured Streaming (Cửa sổ Terminal 2):**
   ```bash
   python streaming/stream_jobs.py
   ```
5. **Khởi động API Serving cho Frontend (Cửa sổ Terminal 3):**
   ```bash
   uvicorn services.api_serving:app --port 8000 --reload
   ```
6. **Bắn dữ liệu Stream giả lập (Cửa sổ Terminal 4):**
   ```bash
   python producer/produce_jobs.py
   ```
7. **Kiểm tra API:** Truy cập trình duyệt `http://localhost:8000/docs`. (Sau này có thể deploy trên domain khác)

