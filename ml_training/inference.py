"""
========================================================================================
OCCUPIFY - MACHINE LEARNING INFERENCE SERVICE (STAGE-2 RE-RANKER)
Mô hình: XGBRanker (LambdaMART)
File: ml_training/inference.py

Hỗ trợ 2 chế độ đầu vào (Zero Hardcoded Seed Data):
1. Real-time Serving: Nhận trực tiếp candidate dict và list[dict] jobs từ Serving API.
2. Batch CLI: Đọc danh sách jobs từ file CSV hoặc JSON, nhận hồ sơ ứng viên từ file
   hoặc tham số dòng lệnh, và hỗ trợ xuất kết quả ra CSV/JSON.

Tích hợp JobEmbedder (Stage-1 Retrieval / Fallback Semantic Scoring):
Tự động gọi JobEmbedder từ services/embedder.py để tính cosine similarity với
candidate description khi dữ liệu việc làm đầu vào chưa có trường semantic_similarity.
========================================================================================
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
import xgboost as xgb

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Đảm bảo import được các module từ root workspace
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from ml_training.data_preprocessing import JobFeaturePreprocessor, FEATURE_COLS
except ImportError:
    from data_preprocessing import JobFeaturePreprocessor, FEATURE_COLS


class JobRankerInference:
    """Module suy luận và xếp hạng công việc cho ứng viên sử dụng XGBRanker."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self._resolve_model_path()
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Không tìm thấy checkpoint mô hình tại: {self.model_path}")

        self.ranker = xgb.XGBRanker()
        self.ranker.load_model(self.model_path)
        self.preprocessor = JobFeaturePreprocessor()
        self._embedder = None

    @staticmethod
    def _resolve_model_path() -> str:
        candidates = [
            os.path.join(current_dir, "models", "best_xgb_ranker.json"),
            os.path.join(current_dir, "best_xgb_ranker.json"),
            os.path.join(current_dir, "..", "dataset", "best_xgb_ranker.json")
        ]
        for p in candidates:
            if os.path.exists(p):
                return os.path.abspath(p)
        return os.path.abspath(candidates[0])

    def _get_embedder(self):
        """Khởi tạo lazy-loading cho JobEmbedder (tiết kiệm bộ nhớ khi không cần dùng)."""
        if self._embedder is None:
            try:
                from services.embedder import JobEmbedder
            except ImportError:
                if root_dir not in sys.path:
                    sys.path.insert(0, root_dir)
                from services.embedder import JobEmbedder
            self._embedder = JobEmbedder()
        return self._embedder

    def _compute_semantic_similarity(
        self,
        candidate_dict: Dict[str, Any],
        jobs_list: List[Dict[str, Any]]
    ) -> None:
        """
        Tự động gọi JobEmbedder từ services/embedder.py để tính cosine similarity
        giữa candidate description và từng công việc trước khi đưa vào XGBRanker.
        """
        # 1. Trích xuất văn bản mô tả ứng viên
        candidate_desc = str(candidate_dict.get("description") or "").strip()
        if not candidate_desc:
            parts = []
            if r := candidate_dict.get("role") or candidate_dict.get("role_category"):
                parts.append(f"Role: {r}")
            if s := candidate_dict.get("skills"):
                parts.append(f"Skills: {', '.join(s) if isinstance(s, list) else s}")
            if lvl := candidate_dict.get("level") or candidate_dict.get("target_level"):
                parts.append(f"Level: {lvl}")
            candidate_desc = "\n".join(parts) if parts else "Software Developer"

        # 2. Định dạng văn bản cho danh sách việc làm
        try:
            from services.embedder import format_job_text
        except ImportError:
            if root_dir not in sys.path:
                sys.path.insert(0, root_dir)
            from services.embedder import format_job_text

        embedder = self._get_embedder()
        dev = embedder.device
        if dev.startswith("cuda"):
            import torch
            dev_name = f"GPU ({torch.cuda.get_device_name(0)})"
        else:
            dev_name = "CPU"
        print(f"  -> Đang tính toán semantic_similarity cho {len(jobs_list):,} công việc trên {dev_name}...")

        query_vec = np.array(embedder.embed_query(candidate_desc), dtype=np.float32)

        job_texts = []
        for job in jobs_list:
            t = format_job_text(job)
            if not t.strip():
                t = str(job.get("title") or job.get("Tieu_De") or job.get("Ten_Cong_Viec") or "Job Posting")
            job_texts.append(t)

        # 3. Tính toán embedding vector theo batch và cosine similarity
        job_vectors = embedder.embed_texts(job_texts, batch_size=64)
        job_matrix = np.array(job_vectors, dtype=np.float32)

        # Vì vectors đã được chuẩn hóa L2 (normalize_embeddings=True) nên dot product chính là cosine similarity
        cosine_sims = np.dot(job_matrix, query_vec)

        for job, sim in zip(jobs_list, cosine_sims):
            job["semantic_similarity"] = round(float(np.clip(sim, 0.0, 1.0)), 4)

    @staticmethod
    def load_jobs(jobs_input: Union[str, List[Dict[str, Any]], pd.DataFrame]) -> List[Dict[str, Any]]:
        """Nạp danh sách việc làm linh hoạt từ file CSV, JSON, DataFrame hoặc List[Dict]."""
        if isinstance(jobs_input, list):
            return jobs_input
        if isinstance(jobs_input, pd.DataFrame):
            return jobs_input.to_dict('records')
        if isinstance(jobs_input, str):
            if not os.path.exists(jobs_input):
                raise FileNotFoundError(f"Không tìm thấy file jobs tại: {jobs_input}")
            if jobs_input.lower().endswith('.csv'):
                return pd.read_csv(jobs_input).to_dict('records')
            if jobs_input.lower().endswith('.json'):
                with open(jobs_input, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data if isinstance(data, list) else [data]
            raise ValueError(f"Định dạng file không hỗ trợ: {jobs_input}. Vui lòng dùng .csv hoặc .json")
        raise TypeError(f"Kiểu dữ liệu jobs_input không hợp lệ: {type(jobs_input)}")

    @staticmethod
    def load_candidate(candidate_input: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Nạp hồ sơ ứng viên từ file JSON hoặc Dictionary."""
        if isinstance(candidate_input, dict):
            return candidate_input
        if isinstance(candidate_input, str):
            if os.path.exists(candidate_input):
                with open(candidate_input, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data[0] if isinstance(data, list) else data
            # Hỗ trợ chuỗi JSON inline
            return json.loads(candidate_input)
        raise TypeError(f"Kiểu dữ liệu candidate_input không hợp lệ: {type(candidate_input)}")

    def rank(
        self,
        candidate: Union[Dict[str, Any], str],
        jobs: Union[List[Dict[str, Any]], pd.DataFrame, str],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Xếp hạng danh sách việc làm theo mức độ phù hợp với ứng viên.

        Args:
            candidate: Dict hoặc đường dẫn file .json chứa thông tin ứng viên
            jobs: List[Dict], DataFrame hoặc đường dẫn file .csv / .json chứa danh sách công việc
            top_k: Số lượng công việc tối đa trả về sau khi xếp hạng

        Returns:
            List[Dict]: Danh sách công việc đã gán rank_score, final_rank và sắp xếp giảm dần.
        """
        candidate_dict = self.load_candidate(candidate)
        jobs_list = self.load_jobs(jobs)

        if not jobs_list:
            return []

        # Tự động tính semantic_similarity nếu chưa có
        needs_semantic = any(job.get('semantic_similarity') is None for job in jobs_list)
        if needs_semantic:
            self._compute_semantic_similarity(candidate_dict, jobs_list)

        # 1. Trích xuất ma trận 23 đặc trưng (sử dụng Candidate Context Caching)
        df_features = self.preprocessor.transform(candidate_dict, jobs_list)

        # 2. Dự đoán điểm số mức độ phù hợp
        scores = self.ranker.predict(df_features[FEATURE_COLS])

        # 3. Gán điểm và sắp xếp thứ hạng
        ranked_jobs = []
        for job, score in zip(jobs_list, scores):
            item = dict(job)
            item["rank_score"] = round(float(score), 4)
            ranked_jobs.append(item)

        ranked_jobs.sort(key=lambda x: x["rank_score"], reverse=True)

        for rank_idx, item in enumerate(ranked_jobs, start=1):
            item["final_rank"] = rank_idx

        return ranked_jobs[:top_k] if top_k else ranked_jobs


def rank_jobs(
    candidate: Union[Dict[str, Any], str],
    jobs: Union[List[Dict[str, Any]], pd.DataFrame, str],
    model_path: Optional[str] = None,
    top_k: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Hàm tiện ích gọi trực tiếp mà không cần khởi tạo instance."""
    ranker = JobRankerInference(model_path=model_path)
    return ranker.rank(candidate, jobs, top_k=top_k)


def main():
    parser = argparse.ArgumentParser(description="Occupify ML Inference - Xếp hạng công việc cho ứng viên")
    parser.add_argument("--jobs", type=str, required=True, help="Đường dẫn file công việc (.csv hoặc .json)")
    parser.add_argument("--candidate", type=str, default="", help="Đường dẫn file hồ sơ ứng viên (.json)")
    parser.add_argument("--role", type=str, default="", help="Ngành nghề ứng viên (vd: software, data, ai)")
    parser.add_argument("--level", type=str, default="Middle", help="Cấp bậc ứng viên (vd: Junior, Middle, Senior)")
    parser.add_argument("--skills", type=str, default="", help="Danh sách kỹ năng ứng viên (phân cách bằng dấu phẩy)")
    parser.add_argument("--exp", type=float, default=2.0, help="Số năm kinh nghiệm")
    parser.add_argument("--salary", type=float, default=25000000.0, help="Mức lương kỳ vọng (VND)")
    parser.add_argument("--location", type=str, default="Hồ Chí Minh", help="Địa điểm tìm việc")
    parser.add_argument("--top_k", type=int, default=10, help="Số lượng kết quả cần lấy (mặc định: 10)")
    parser.add_argument("--output", type=str, default="", help="Đường dẫn file xuất kết quả (.csv hoặc .json)")
    parser.add_argument("--model_path", type=str, default="", help="Đường dẫn checkpoint mô hình tùy chọn")
    args = parser.parse_args()

    # Xây dựng hồ sơ candidate từ file hoặc từ CLI arguments
    if args.candidate and os.path.exists(args.candidate):
        with open(args.candidate, 'r', encoding='utf-8') as f:
            data = json.load(f)
            candidate = data[0] if isinstance(data, list) else data
    else:
        candidate = {
            "role": args.role,
            "level": args.level,
            "skills": [s.strip() for s in args.skills.split(",") if s.strip()],
            "experience_years": args.exp,
            "expected_salary": args.salary,
            "location": args.location
        }

    ranker = JobRankerInference(model_path=args.model_path or None)
    results = ranker.rank(candidate, args.jobs, top_k=args.top_k)

    print("==================================================================")
    print("KẾT QUẢ XẾP HẠNG CÔNG VIỆC (OCCUPIFY ML INFERENCE)")
    print("==================================================================")
    print(f"Tổng số công việc trả về: {len(results):,} (Top {args.top_k})")
    for job in results:
        title = job.get('title') or job.get('Tieu_De') or job.get('Ten_Cong_Viec') or 'Unknown Title'
        job_id = job.get('id') or job.get('ID') or job.get('job_id') or 'N/A'
        sem = job.get('semantic_similarity', 'N/A')
        print(f"  #{job['final_rank']:>2} [Score: {job['rank_score']:+.4f} | SemSim: {sem}] {title:<45} (ID: {job_id})")

    # Xuất file nếu người dùng chỉ định
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        if args.output.lower().endswith('.csv'):
            pd.DataFrame(results).to_csv(args.output, index=False, encoding='utf-8-sig')
        else:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Đã xuất kết quả xếp hạng ra: {args.output}")


if __name__ == '__main__':
    main()
