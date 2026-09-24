# Thiết kế Hệ thống Gợi ý & Tìm kiếm Job Real-time (SE363 Compliance)
**Kiến trúc:** Kafka → Spark Structured Streaming → AI Processing → Storage → Serving. Kiến trúc này sẽ thiên về Kappa architecture (Hoặc Event-Driven Streaming Architecture).

## 1. Tổng quan
- **Bài toán:** Gợi ý/xếp hạng job dựa trên profile user (skills, lương, kinh nghiệm) với dữ liệu job và profile cập nhật liên tục.
- **AI Workload (Đủ sâu):** Không dùng classification đơn giản. Sử dụng **Streaming Semantic Embeddings (Vector Search)** để hiểu ngữ nghĩa kỹ năng/mô tả, kết hợp **Dynamic Feature Scoring** trên luồng streaming.
- **Kiến trúc AI (Theo Slide 14):** Sử dụng hướng triển khai **Served AI** (Spark Streaming gọi API Embedding Service) để tách biệt tài nguyên inference, đảm bảo scalability.
- **Tinh thần "Streaming AI System" (Theo Slide 5):** AI không chạy offline rồi gắn Kafka hình thức. Quá trình *Embedding generation* và *Feature updating* diễn ra trực tiếp trong Spark Structured Streaming.
---

## 2. Kiến trúc Pipeline (Scalable Architecture)

### 2.1. Sơ đồ luồng dữ liệu & AI Integration
`Data Sources` → `Kafka` → `Spark Structured Streaming` → [**Served AI: Embedding API**] → `Vector/Feature Storage (Elasticsearch)` → `API Serving`

### 2.2. Giải thích chi tiết (Why these choices?)
1. **Apache Kafka:** Tiếp nhận 2 luồng `user-profile-stream` và `job-posting-stream`. Đảm bảo không mất dữ liệu, cho phép replay nếu pipeline AI bị nghẽn.
2. **Spark Structured Streaming (Core Processing):**
   - *Vai trò:* Xử lý micro-batch. Thực hiện *data cleaning*, *feature engineering* (tính toán khoảng cách lương, kinh nghiệm) và điều phối gọi AI service.
   - *Tránh over-engineer:* Dùng micro-batch (interval 5-10s) thay vì Continuous Processing để cân bằng giữa độ trễ và khả năng chịu lỗi (fault-tolerance) của Spark.
3. **Served AI - Embedding Service (Theo Slide 14):**
   - *Vai trò:* Một FastAPI/Flask service chứa mô hình **Sentence-Transformers (All-MiniLM-L6-v2)**.
   - *Tại sao dùng Served AI mà không nhúng vào Spark (Embedded)?* Model NLP nặng, cần GPU để inference nhanh. Tách ra thành AI Service giúp Spark không bị nghẽn cổ chai, dễ dàng scale ngang AI service độc lập với Spark cluster.
4. **Storage & Serving (Elasticsearch với Dense Vector):**
   - *Vai trò:* Lưu trữ vector của Job và User. Hỗ trợ tìm kiếm tương đồng ngữ nghĩa (KNN) và filter các điều kiện cứng (cd: lương,...) cùng lúc.

---

## 3. Dữ liệu Đầu vào & Đầu ra (Data I/O)

### 3.1. Đầu vào (Streaming via Kafka)
| Field | Data Type | Mục đích xử lý trên Stream |
| :--- | :--- | :--- |
| `user_id` | String | Định danh, dùng làm key cho state management trong Spark. |
| `skills` | List[String] | Đưa qua **AI Service** để chuyển thành Vector Embedding. |
| `description` | String | Đưa qua **AI Service** để trích xuất ngữ nghĩa ngầm hiểu. |
| `expected_salary` | Integer | Spark tính toán trực tiếp `salary_match_score` (không cần AI). |
| `experience_years` | Integer | Spark tính toán `experience_gap` (không cần AI). |

### 3.2. Đầu ra (Serving API)
Danh sách Top-K jobs đã được rank, trả về cho ứng dụng.
```json
{
  "user_id": "u123",
  "jobs": [
    {"job_id": "j456", "semantic_score": 0.88, "rule_score": 0.95, "final_rank": 1},
    ...
  ]
}
```

## 4. AI Workload & Cơ chế "Streaming AI" (Trọng tâm)
Thay vì dùng Online Learning thuần túy (dễ mất ổn định), chúng ta sử dụng cơ chế Streaming Embedding Updates và Continuous Feature Scoring.
### 4.1. Giai đoạn 1: Semantic Understanding (Served AI)
- **Model**: Pre-trained Sentence-Transformers (Chạy trên AI Service).
- **Luồng Streaming**:
    - Spark đọc micro-batch từ Kafka.
    - Spark gọi batch API đến AI Service để convert skills + description thành Vector Embeddings (kích thước 384 chiều).
    - Spark push vector này vào Elasticsearch (cập nhật real-time).
    - **Ý nghĩa**: Hệ thống hiểu được "ReactJS" và "React.js" là một, hoặc "Machine Learning" liên quan đến "Python". Đây là phần "AI đủ sâu" theo yêu cầu SE363.
### 4.2. Giai đoạn 2: Dynamic Rule-Based Ranking (Embedded trong Spark)
- Khi user request tìm kiếm, Elasticsearch trả về Top 50 job có semantic_score (vector similarity) cao nhất.
- Spark / Application Layer sẽ tính toán final_score dựa trên các ràng buộc nghiệp vụ (Business Rules) được cập nhật liên tục từ stream:
  `final_score = (semantic_score * 0.6) + (salary_match * 0.2) + (experience_match * 0.2)`
- Lọc (Hard Filter): Job có lương < mức lương tối thiểu của user → Loại ngay lập tức.

## 5. Đánh giá chất lượng (Metrics theo Slide 8)
### 5.1. AI Quality (Chất lượng mô hình)
- **Recall@K** & **nDCG@K**: Đo lường xem trong Top K job gợi ý, có bao nhiêu job thực sự liên quan về mặt ngữ nghĩa (dựa trên tập test label sẵn).
- **Ablation Study (Theo Slide 8)**: So sánh hệ thống Chỉ dùng Rule (Lương/Kinh nghiệm) vs Hệ thống Hybrid (Rule + Semantic Embedding) để chứng minh việc tích hợp AI thực sự mang lại hiệu quả.
### 5.2. System Performance (Hiệu năng hệ thống Big Data)
- **Kafka Lag**: Độ trễ giữa lúc data được produce và lúc Spark consumer đọc được. (Mục tiêu: < 1s).
- **Indexing Lag**: Thời gian từ lúc Spark xử lý xong vector đến lúc Elasticsearch index xong và có thể search được. (Mục tiêu: < 2s).
- **AI Inference Latency**: Thời gian AI Service (Embedding) phản hồi lại cho Spark.
- **Throughput**: Số lượng profiles/jobs hệ thống xử lý được mỗi giây khi scale-up.


## 6. Khả năng mở rộng (Scalability - Theo Slide 3 & 15)
Khi dữ liệu tăng gấp 10 lần:
- **Kafka**: Tăng số lượng partition.
- **Spark**: Tăng số lượng executor, Spark Structured Streaming tự động phân tán xử lý micro-batch.
- **AI Service**: Tăng số lượng replica của FastAPI server, đặt sau một Load Balancer.
- **Elasticsearch**: Thêm node, shard lại (sharding) index.
Kiến trúc này chứng minh được khả năng scale-up thực tế, không chỉ là demo trên 1 máy local.

## 7. Tài liệu tham khảo (References)
- **SE363 Course Guidance**: Nhấn mạnh vào kiến trúc Lambda/Streaming AI, Served AI pattern.
- **Recommender Systems**:
  - **Real-Time Recommendation** (Slide 12): Sử dụng Embedding/Vector search kết hợp với filtering.
- **Apache Spark & Kafka**:
  - **Spark Structured Streaming + Kafka Integration Guide**.
- **Evaluation Metrics**:
  - **nDCG & Recall@k** cho Information Retrieval & Recommendation.

## 8. Một vài lý do khác trong việc lựa chọn kiến trúc và công nghệ 
1. Tại sao lại là Kappa Architecture?
- Lý do: Kappa loại bỏ lớp Batch phức tạp của Lambda, chỉ sử dụng một lớp Stream duy nhất (Spark Structured Streaming) để xử lý cả dữ liệu thời gian thực và lịch sử (thông qua cơ chế replay từ Kafka/HDFS).
- Lợi ích cho đồ án: Tránh việc phải viết logic phức tạp để gộp kết quả giữa batch và speed layer. Điều này giảm độ trễ, đơn giản hóa kiến trúc, và phù hợp nhất cho bài toán Recommendation cần cập nhật trạng thái user/job liên tục.

2. Tại sao phải train model? Và nên dùng model nào?
- Một model có sẵn (ví dụ: BERT, Sentence-Transformers) chỉ hiểu về ngôn ngữ tự nhiên, nó không hiểu về logic của thị trường lao động
- Giảng viên không chỉ đánh giá kết quả cuối cùng (user có tìm được job không), mà họ đánh giá khả năng xây dựng pipeline xử lý dữ liệu phân tán. Nếu bạn dùng model có sẵn, bạn chỉ đang làm một bài toán Information Retrieval (Tìm kiếm thông tin) thuần túy.
    - Khi tự train model, bạn mới thể hiện được các kỹ năng Big Data cốt lõi:
    - Làm thế nào để lưu trữ historical data trên HDFS?
    - Làm thế nào để Spark đọc dữ liệu từ HDFS, xử lý feature engineering phân tán?
    - Làm thế nào để đóng gói (package) và serve model đó lên hệ thống real-time?
    - => Bỏ qua bước train = Bỏ qua phần "Hardcore" nhất của môn Big Data.
- Nên dùng model nào: XGBoost/LightGBM (cho Learning to Rank) hoặc ALS (Alternating Least Squares).
    - Lý do: Slide 12 gợi ý rõ ràng dùng "ALS hoặc sequence/Transformer" cho Real-Time Recommendation. Các model tree-based (XGBoost) hoặc ALS tương thích tuyệt đối với Spark, xử lý tốt dữ liệu dạng bảng, tốc độ inference cực nhanh và không cần GPU.

3. Tại sao áp dụng một model Deep Learning để xử lý dữ liệu? Và nên dùng model nào?
- Để xử lý dữ liệu phi cấu trúc (mô tả công việc, danh sách kỹ năng) mà các phương pháp so khớp từ khóa truyền thống (như TF-IDF) không hiểu được ngữ nghĩa. Điều này đáp ứng yêu cầu "AI workload đủ sâu" (Slide 6).
- Nên dùng model nào: Pre-trained Sentence-Transformers (ví dụ: all-MiniLM-L6-v2 hoặc PhoBERT cho tiếng Việt).
- Lý do: Đây là mô hình nhẹ, có thể triển khai theo kiến trúc Served AI (gọi qua API, như Slide 7 & 14 hướng dẫn), không cần train từ đầu, nhưng vẫn tạo ra vector embedding chất lượng cao để so sánh độ tương đồng.

4. Tại sao lại sử dụng các metrics đánh giá được liệt kê? Có phải yêu cầu đồ án không?
- Một hệ thống Big Data + AI cần được đánh giá toàn diện trên 2 khía cạnh:
    - Chất lượng AI: Gợi ý có đúng ý người dùng không? (Dùng nDCG@K, Recall@K).
    - Hiệu năng hệ thống: Pipeline có xử lý kịp luồng dữ liệu liên tục không? (Dùng Kafka lag, Indexing lag, Throughput).
- Là yêu cầu bắt buộc của đồ án: Slide 8 yêu cầu rõ ràng sinh viên phải trình bày cả AI Quality (Retrieval metrics: Recall@k, nDCG, Ablation) và System Performance (Latency, Throughput, Kafka lag/ indexing lag). Thiếu một trong hai nhóm metric này thì "không thể" chứng minh được hệ thống "có thể scale khi triển khai thực tế" (Slide 3).

5. Tại sao không dùng continous processing thay vì micro-batch?
- Là một chế độ xử lý dữ liệu từng bản ghi (record-by-record) trong Spark Structured Streaming, giúp đạt độ trễ cực thấp (dưới 1 mili-giây), mô phỏng cách hoạt động của các engine thuần streaming như Apache Flink.
-  Nếu xử lý từng bản ghi, Spark sẽ liên tục gọi API Embedding cho từng job/user riêng lẻ, gây nghẽn cổ chai hoặc sập AI Service. Chế độ Micro-batch (mặc định) cho phép gom nhóm dữ liệu để gọi API theo lô (batch), tối ưu hiệu năng và băng thông mạng hơn nhiều.
- Dễ debug và fault-tolerance: Kiến trúc Micro-batch cho phép Spark dễ dàng quản lý trạng thái và thực hiện restart/replay dữ liệu khi có lỗi.
- Đồ án chỉ yêu cầu near real-time: Kiến trúc micro-batch (với interval 5-10s) đã là quá đủ cho bài toán Recommendation.
