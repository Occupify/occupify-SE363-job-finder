"""
========================================================================================
OCCUPIFY - MACHINE LEARNING TRAINING PIPELINE (STAGE-2 RE-RANKER)
Mô hình: XGBRanker (LambdaMART / Learning-to-Rank)
File: ml_training/train.py

Chức năng:
1. Nạp tập Train (train.csv) và Validation (val.csv) đã group-split theo session_id.
2. Huấn luyện mô hình XGBRanker với 23 đặc trưng chuẩn hóa (Zero Training-Serving Skew).
3. Early Stopping trên tập Val theo chỉ số NDCG@5.
4. Trích xuất Feature Importance và lưu checkpoint mô hình JSON cùng training summary.
========================================================================================
"""

import os
import sys
import time
import json
import argparse
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

try:
    import xgboost as xgb
except ImportError:
    print("[LỖI] Thiếu thư viện xgboost. Vui lòng cài đặt: pip install xgboost")
    sys.exit(1)

# Nạp 23 đặc trưng từ module tiền xử lý chung (DRY - Single Source of Truth)
try:
    from ml_training.data_preprocessing import FEATURE_COLS
except ImportError:
    from data_preprocessing import FEATURE_COLS

# Cấu hình siêu tham số mặc định cho XGBRanker
DEFAULT_HYPERPARAMS = {
    "objective": "rank:ndcg",
    "eval_metric": "ndcg@5",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42
}


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình XGBRanker cho Occupify Job Finder")
    parser.add_argument("--data_dir", type=str, default="", help="Thư mục chứa train.csv và val.csv")
    parser.add_argument("--model_dir", type=str, default="", help="Thư mục lưu mô hình sau khi train")
    parser.add_argument("--n_estimators", type=int, default=300, help="Số lượng boosting rounds (cây) tối đa")
    parser.add_argument("--learning_rate", type=float, default=0.04, help="Tốc độ học (learning rate)")
    parser.add_argument("--max_depth", type=int, default=5, help="Độ sâu tối đa của cây quyết định")
    parser.add_argument("--early_stopping_rounds", type=int, default=25, help="Số vòng dừng sớm nếu val metric không tăng")
    parser.add_argument("--offer_weight", type=float, default=1.0, help="Trọng số nhóm truy vấn cho session chứa Offer (label=3)")
    parser.add_argument("--interview_weight", type=float, default=1.0, help="Trọng số nhóm truy vấn cho session chứa Interview (label=2)")
    parser.add_argument("--gain_map", type=str, default="", help="Ánh xạ gain tùy chỉnh dạng '0:0,1:1,2:3,3:7'")
    parser.add_argument("--merge_interview_offer", action="store_true", help="Gộp nhãn Interview (2) và Offer (3) thành 2")
    return parser.parse_args()


def resolve_data_dir(custom_path=""):
    if custom_path and os.path.exists(custom_path):
        return custom_path

    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(current_dir, "dataset"),
        os.path.join(current_dir, "dataset_job_candidate"),
        os.path.join(current_dir, "..", "dataset", "dataset"),
        os.path.join(current_dir, "..", "data")
    ]
    for p in candidates:
        if os.path.exists(os.path.join(p, "train.csv")):
            return os.path.abspath(p)
    raise FileNotFoundError(f"Không tìm thấy thư mục chứa train.csv trong các đường dẫn: {candidates}")


def resolve_model_dir(custom_path=""):
    if custom_path:
        os.makedirs(custom_path, exist_ok=True)
        return os.path.abspath(custom_path)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(current_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    return os.path.abspath(model_dir)


def load_data(data_dir):
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")

    print(f"  -> Đọc tập Train: {train_path}...")
    train_df = pd.read_csv(train_path).sort_values('session_id').reset_index(drop=True)
    print(f"  -> Đọc tập Val:   {val_path}...")
    val_df = pd.read_csv(val_path).sort_values('session_id').reset_index(drop=True)

    # Kiểm tra cột đặc trưng
    missing_train = [c for c in FEATURE_COLS if c not in train_df.columns]
    missing_val = [c for c in FEATURE_COLS if c not in val_df.columns]
    if missing_train or missing_val:
        raise ValueError(f"Thiếu đặc trưng trong dataset! Train thiếu: {missing_train}, Val thiếu: {missing_val}")

    print(f"  ✓ Nạp thành công: Train ({len(train_df):,} dòng, {train_df['session_id'].nunique():,} sessions) | Val ({len(val_df):,} dòng, {val_df['session_id'].nunique():,} sessions)")
    return train_df, val_df


def train():
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    model_dir = resolve_model_dir(args.model_dir)

    print("==================================================================")
    print("OCCUPIFY ML TRAINING - BẮT ĐẦU HUẤN LUYỆN XGBRANKER")
    print("==================================================================")
    print(f"Thư mục dữ liệu:   {data_dir}")
    print(f"Thư mục lưu model: {model_dir}")

    # Bước 1: Nạp dữ liệu
    print("\n[Bước 1/3] Nạp và kiểm tra dữ liệu...")
    train_df, val_df = load_data(data_dir)

    X_train, y_train = train_df[FEATURE_COLS], train_df['label'].copy()
    group_train = train_df['session_id'].value_counts(sort=False).to_numpy()

    X_val, y_val = val_df[FEATURE_COLS], val_df['label'].copy()
    group_val = val_df['session_id'].value_counts(sort=False).to_numpy()

    # Tùy chọn xử lý lệch lớp Offer (gộp Interview+Offer, gain mapping, hoặc trọng số nhóm truy vấn)
    sample_weight = None
    if args.offer_weight != 1.0 or args.interview_weight != 1.0:
        grp_max = train_df.groupby('session_id', sort=False)['label'].max().to_numpy()
        sample_weight = pd.Series(1.0, index=range(len(grp_max)), dtype=float).to_numpy()
        sample_weight[grp_max == 2] = args.interview_weight
        sample_weight[grp_max == 3] = args.offer_weight

    if args.merge_interview_offer:
        y_train = y_train.map({0: 0, 1: 1, 2: 2, 3: 2})
        y_val = y_val.map({0: 0, 1: 1, 2: 2, 3: 2})
    elif args.gain_map:
        gmap = {int(k): int(v) for k, v in (pair.split(':') for pair in args.gain_map.split(','))}
        y_train = y_train.map(gmap)
        y_val = y_val.map(gmap)

    # Bước 2: Khởi tạo và huấn luyện XGBRanker (gộp tham số sạch sẽ)
    print("\n[Bước 2/3] Huấn luyện mô hình XGBRanker...")
    model_params = {
        **DEFAULT_HYPERPARAMS,
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth": args.max_depth,
        "early_stopping_rounds": args.early_stopping_rounds
    }
    ranker = xgb.XGBRanker(**model_params)

    start_train_t = time.time()
    ranker.fit(
        X_train, y_train,
        group=group_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        eval_group=[group_val],
        verbose=10
    )
    train_duration = time.time() - start_train_t

    best_iter = getattr(ranker, 'best_iteration', None)
    best_score = getattr(ranker, 'best_score', None)
    print(f"\n  ✓ Huấn luyện hoàn tất trong {train_duration:.2f} giây!")
    print(f"  ★ Vòng lặp tối ưu (best_iteration): {best_iter}")
    if best_score is not None:
        print(f"  ★ Điểm NDCG@5 tốt nhất trên tập Validation: {best_score:.4f}")

    # Bước 3: Feature Importance và Lưu mô hình
    print("\n[Bước 3/3] Trích xuất Feature Importance và Lưu mô hình...")
    fi = pd.Series(ranker.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nBảng xếp hạng Feature Importance:")
    for r, (feat, imp) in enumerate(fi.items(), start=1):
        bar = "█" * int(imp * 100)
        print(f"  {r:>2}. {feat:<28}: {imp*100:6.2f}% {bar}")

    # Lưu checkpoint model JSON
    model_json_path = os.path.join(model_dir, "best_xgb_ranker.json")
    ranker.save_model(model_json_path)

    # Lưu training summary metadata
    summary = {
        "model_type": "XGBRanker",
        "train_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features_count": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "parameters": model_params,
        "training_stats": {
            "train_rows": len(train_df),
            "train_sessions": len(group_train),
            "val_rows": len(val_df),
            "val_sessions": len(group_val),
            "best_iteration": int(best_iter) if best_iter is not None else None,
            "best_val_ndcg5": float(best_score) if best_score is not None else None,
            "train_duration_sec": round(train_duration, 2)
        },
        "feature_importance": {k: float(v) for k, v in fi.items()}
    }

    summary_path = os.path.join(model_dir, "training_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 66)
    print(f"  - Model checkpoint: {model_json_path}")
    print(f"  - Training summary: {summary_path}")
    print("=" * 66)


if __name__ == '__main__':
    train()
