"""
========================================================================================
OCCUPIFY - MACHINE LEARNING EVALUATION PIPELINE (STAGE-2 RE-RANKER)
Mô hình: XGBRanker (LambdaMART / Learning-to-Rank)
File: ml_training/eval.py

Chức năng:
1. Nạp mô hình XGBRanker đã huấn luyện (best_xgb_ranker.json).
2. Nạp tập kiểm thử độc lập (test.csv).
3. Đánh giá chất lượng xếp hạng với hệ thống độ đo chuẩn công nghiệp:
   - NDCG@1, NDCG@3, NDCG@5, NDCG@10 (Normalized Discounted Cumulative Gain)
   - MRR (Mean Reciprocal Rank)
   - MAP@5, MAP@10 (Mean Average Precision)
   - Precision@1, Precision@3, Precision@5, Precision@10
   - Recall@5, Recall@10
   - Hit Rate@1, Hit Rate@3, Hit Rate@5, Hit Rate@10 (HR@K)
4. Tối ưu hóa: Vectorized Discounts & Vectorized MAP calculation.
5. Xuất báo cáo đánh giá định dạng JSON ra thư mục evaluation/results.
========================================================================================
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

try:
    import xgboost as xgb
except ImportError:
    print("[LỖI] Thiếu thư viện xgboost. Vui lòng cài đặt: pip install xgboost")
    sys.exit(1)

# Tái sử dụng 23 đặc trưng chuẩn (DRY)
try:
    from ml_training.data_preprocessing import FEATURE_COLS
except ImportError:
    from data_preprocessing import FEATURE_COLS

# Bảng tra cứu discount cố định 1 / log2(i + 1) từ i=1 đến 30 (tránh tính lại hàng chục nghìn lần)
DISCOUNTS = 1.0 / np.log2(np.arange(2, 32))


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình XGBRanker trên tập Test")
    parser.add_argument("--model_path", type=str, default="", help="Đường dẫn đến file checkpoint best_xgb_ranker.json")
    parser.add_argument("--test_path", type=str, default="", help="Đường dẫn đến file test.csv")
    parser.add_argument("--output_json", type=str, default="", help="Đường dẫn xuất kết quả JSON")
    parser.add_argument("--rel_threshold", type=int, default=1, help="Ngưỡng nhãn được coi là Relevant (mặc định >= 1)")
    return parser.parse_args()


def resolve_model_path(custom_path=""):
    if custom_path and os.path.exists(custom_path):
        return os.path.abspath(custom_path)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(current_dir, "models", "best_xgb_ranker.json"),
        os.path.join(current_dir, "best_xgb_ranker.json"),
        os.path.join(current_dir, "..", "dataset", "best_xgb_ranker.json")
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError(f"Không tìm thấy file model trong các đường dẫn: {candidates}")


def resolve_test_path(custom_path=""):
    if custom_path and os.path.exists(custom_path):
        return os.path.abspath(custom_path)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(current_dir, "dataset", "test.csv"),
        os.path.join(current_dir, "dataset_job_candidate", "test.csv"),
        os.path.join(current_dir, "..", "dataset", "dataset", "test.csv"),
        os.path.join(current_dir, "..", "data", "test.csv")
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError(f"Không tìm thấy file test.csv trong các đường dẫn: {candidates}")


def compute_ndcg_at_k(sorted_labels: np.ndarray, ideal_labels: np.ndarray, k: int) -> float:
    """Tính NDCG@K với discount đã được tiền cấp phát (vectorized)."""
    s_k = sorted_labels[:k]
    i_k = ideal_labels[:k]
    dcg = np.sum((2.0**s_k - 1.0) * DISCOUNTS[:len(s_k)])
    idcg = np.sum((2.0**i_k - 1.0) * DISCOUNTS[:len(i_k)])
    return float(dcg / idcg) if idcg > 0 else 1.0


def compute_metrics_for_session(sorted_labels: np.ndarray, ideal_labels: np.ndarray, rel_thresh: int = 1) -> dict:
    """Tính toán toàn bộ các chỉ số xếp hạng của 1 session đã được vector hóa."""
    is_rel = (sorted_labels >= rel_thresh).astype(int)
    total_rel = int(np.sum(is_rel))
    cum_hits = np.cumsum(is_rel)

    # 1. NDCG@K
    metrics = {f"ndcg@{k}": compute_ndcg_at_k(sorted_labels, ideal_labels, k) for k in (1, 3, 5, 10)}

    # 2. MRR (Vị trí đầu tiên trúng nhãn relevant)
    first_rel = np.argmax(is_rel) if total_rel > 0 else -1
    metrics["mrr"] = (1.0 / (first_rel + 1)) if total_rel > 0 else 0.0

    # 3. Precision@K, Recall@K, HitRate@K
    for k in (1, 3, 5, 10):
        h = int(cum_hits[k - 1]) if len(cum_hits) >= k else (int(cum_hits[-1]) if len(cum_hits) > 0 else 0)
        metrics[f"precision@{k}"] = h / k
        metrics[f"recall@{k}"] = (h / total_rel) if total_rel > 0 else 0.0
        metrics[f"hit_rate@{k}"] = 1.0 if h > 0 else 0.0

    # 4. MAP@K (Mean Average Precision - vector hóa không dùng for lồng nhau)
    for k in (5, 10):
        if total_rel == 0:
            metrics[f"map@{k}"] = 0.0
            continue
        n_eval = min(k, len(sorted_labels))
        precisions = cum_hits[:n_eval] / np.arange(1, n_eval + 1)
        metrics[f"map@{k}"] = float(np.sum(precisions * is_rel[:n_eval]) / min(k, total_rel))

    return metrics


def evaluate():
    args = parse_args()
    model_path = resolve_model_path(args.model_path)
    test_path = resolve_test_path(args.test_path)

    print("==================================================================")
    print("OCCUPIFY ML EVALUATION - ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH TRÊN TẬP TEST")
    print("==================================================================")
    print(f"File mô hình:  {model_path}")
    print(f"File tập test: {test_path}")

    # Bước 1: Nạp mô hình
    print("\n[Bước 1/3] Đang nạp mô hình XGBRanker...")
    ranker = xgb.XGBRanker()
    ranker.load_model(model_path)
    print("  ✓ Nạp mô hình thành công!")

    # Bước 2: Nạp tập test và dự đoán
    print("\n[Bước 2/3] Đang nạp tập test và thực hiện xếp hạng...")
    test_df = pd.read_csv(test_path).sort_values('session_id').reset_index(drop=True)

    t0 = time.time()
    preds = ranker.predict(test_df[FEATURE_COLS])
    inference_time = time.time() - t0

    test_eval_df = test_df[['session_id', 'label']].copy()
    test_eval_df['pred_score'] = preds
    print(f"  ✓ Đã dự đoán {len(test_df):,} mẫu trong {inference_time*1000:.1f}ms ({len(test_df)/inference_time:,.0f} samples/s)!")

    # Bước 3: Tính toán từng độ đo
    print(f"\n[Bước 3/3] Đang tính toán các độ đo xếp hạng (Ngưỡng Relevant >= {args.rel_threshold})...")
    grouped = test_eval_df.groupby('session_id', sort=False)

    session_metrics = []
    valid_sessions_count = 0

    for _, grp in grouped:
        labels = grp['label'].to_numpy()
        # Bỏ qua các session không có tương tác hoặc chỉ có 1 job
        if len(grp) < 2 or labels.max() == 0:
            continue
        valid_sessions_count += 1

        sorted_indices = np.argsort(-grp['pred_score'].to_numpy())
        sorted_labels = labels[sorted_indices]
        ideal_labels = np.sort(labels)[::-1]

        m = compute_metrics_for_session(sorted_labels, ideal_labels, rel_thresh=args.rel_threshold)
        session_metrics.append(m)

    # Tổng hợp trung bình (Mean metrics)
    df_metrics = pd.DataFrame(session_metrics)
    summary_results = df_metrics.mean().to_dict()

    # In kết quả dạng bảng chuẩn mực
    print("\n" + "=" * 66)
    print("BẢNG ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH XẾP HẠNG (LTR BENCHMARK)")
    print(f"Số session kiểm thử: {valid_sessions_count:,} / {test_df['session_id'].nunique():,}")
    print("=" * 66)

    print("\n1. ĐỘ ĐO THỨ HẠNG CHUẨN MỰC (RANKING QUALITY):")
    print(f"   ★ NDCG@1  : {summary_results['ndcg@1']:.4f}  (Độ chính xác vị trí Top 1)")
    print(f"   ★ NDCG@3  : {summary_results['ndcg@3']:.4f}")
    print(f"   ★ NDCG@5  : {summary_results['ndcg@5']:.4f}  [Primary Metric - Trọng yếu]")
    print(f"   ★ NDCG@10 : {summary_results['ndcg@10']:.4f}")
    print(f"   ★ MRR     : {summary_results['mrr']:.4f}  (Vị trí trung bình tìm thấy job phù hợp)")

    print("\n2. ĐỘ ĐO CHUẨN XÁC & ĐỘ PHỦ (PRECISION & RECALL):")
    print(f"   • Precision@1 : {summary_results['precision@1']:.4f} ({summary_results['precision@1']*100:.1f}%)")
    print(f"   • Precision@3 : {summary_results['precision@3']:.4f} ({summary_results['precision@3']*100:.1f}%)")
    print(f"   • Precision@5 : {summary_results['precision@5']:.4f} ({summary_results['precision@5']*100:.1f}%)")
    print(f"   • Recall@5    : {summary_results['recall@5']:.4f} ({summary_results['recall@5']*100:.1f}%)")
    print(f"   • Recall@10   : {summary_results['recall@10']:.4f} ({summary_results['recall@10']*100:.1f}%)")

    print("\n3. TỶ LỆ TRÚNG ĐÍCH (HIT RATE):")
    print(f"   • Hit Rate@1  : {summary_results['hit_rate@1']:.4f} ({summary_results['hit_rate@1']*100:.1f}%)")
    print(f"   • Hit Rate@3  : {summary_results['hit_rate@3']:.4f} ({summary_results['hit_rate@3']*100:.1f}%)")
    print(f"   • Hit Rate@5  : {summary_results['hit_rate@5']:.4f} ({summary_results['hit_rate@5']*100:.1f}%)")
    print(f"   • Hit Rate@10 : {summary_results['hit_rate@10']:.4f} ({summary_results['hit_rate@10']*100:.1f}%)")

    print("\n4. MEAN AVERAGE PRECISION:")
    print(f"   • MAP@5       : {summary_results['map@5']:.4f}")
    print(f"   • MAP@10      : {summary_results['map@10']:.4f}")
    print("=" * 66)

    # Xuất file JSON
    current_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = args.output_json or os.path.join(current_dir, "..", "evaluation", "results", "ai_ranking_metrics.json")
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    report_data = {
        "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": model_path,
        "test_file": test_path,
        "total_test_rows": len(test_df),
        "total_sessions": test_df['session_id'].nunique(),
        "valid_evaluated_sessions": valid_sessions_count,
        "relevance_threshold": args.rel_threshold,
        "inference_throughput_samples_per_sec": round(len(test_df) / max(inference_time, 1e-6), 2),
        "metrics": {k: round(float(v), 4) for k, v in summary_results.items()}
    }

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    print(f"\n  ✓ Đã lưu toàn bộ số liệu đánh giá vào: {out_path}")

    return summary_results


if __name__ == '__main__':
    evaluate()
