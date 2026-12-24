#!/usr/bin/env python3
"""Ablation Study: Impact of Negative Sampling in Training XGBRanker.

Compares two XGBRanker models on the EXACT SAME 1:20 Test Pools (Session-Grouped & Chronological):
  1. Train WITH Negative Sampling (1:10 multi-negative pool: real interactions + unseen negatives)
  2. Train WITHOUT Negative Sampling (ONLY real interactions from history.csv — zero synthetic negatives)

Saves:
  - ml_training/models/xgb_ranker_no_neg_sampling.json (new checkpoint trained without synthetic negatives)
  - evaluation/results/neg_sampling_ablation_1to20.json
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.ai_quality.ablation_benchmark import (
    GRAPH_DATA_PATH,
    compute_bm25_scores,
    compute_ranking_metrics,
    load_bm25_tokens,
    train_xgb_ranker,
)
from evaluation.ai_quality.ablation_benchmark_1to50 import (
    build_1to50_test_pool,
    build_features_for_pairs,
    load_entity_tables,
    precompute_bge_entity_vectors,
)
from evaluation.ai_quality.data_split_and_leakage_audit import (
    DATASET_DIR,
    load_aligned_dataset,
    make_chronological_split,
    make_group_split,
)
from ml_training.data_preprocessing import FEATURE_COLS

NUM_EVAL_NEG = 20
MODEL_OUT = REPO_ROOT / "ml_training" / "models" / "xgb_ranker_no_neg_sampling.json"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "neg_sampling_ablation_1to20.json"


def filter_real_only(
    df_split: pd.DataFrame,
    real_pairs: Set[tuple],
    cand_map: Dict[int, dict],
    job_map: Dict[int, dict],
    u_vecs: Dict[int, np.ndarray],
    j_vecs: Dict[int, np.ndarray],
) -> pd.DataFrame:
    """Keeps ONLY real (user_id, job_id) pairs present in history.csv and recomputes zero-skew features."""
    mask = [
        (int(u), int(j)) in real_pairs
        for u, j in zip(df_split["user_id"].values, df_split["job_id"].values)
    ]
    sub = df_split.loc[mask].reset_index(drop=True)
    return build_features_for_pairs(
        sessions=sub["session_id"].tolist(),
        user_ids=sub["user_id"].to_numpy(dtype=np.int64),
        job_ids=sub["job_id"].to_numpy(dtype=np.int64),
        labels=sub["label"].to_numpy(dtype=np.int32),
        cand_map=cand_map,
        job_map=job_map,
        u_vecs=u_vecs,
        j_vecs=j_vecs,
    )


def run_ablation_split(
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    real_pairs: Set[tuple],
    all_user_pos_jobs: Dict[int, Set[int]],
    active_job_pool: np.ndarray,
    cand_map: Dict[int, dict],
    job_map: Dict[int, dict],
    u_vecs: Dict[int, np.ndarray],
    j_vecs: Dict[int, np.ndarray],
    cand_tokens: Dict[int, list],
    job_tokens: Dict[int, list],
    save_ckpt: bool = False,
) -> dict:
    print(f"\n{'=' * 74}")
    print(f"NEGATIVE SAMPLING ABLATION (Pool 1:{NUM_EVAL_NEG}) — {split_name}")
    print(f"{'=' * 74}")

    # 1. Build Train WITH Negative Sampling (1:10 from train jobs only)
    train_job_pool = train_df["job_id"].unique().astype(np.int64)
    tr_user_pos: Dict[int, Set[int]] = {}
    for cid, jid in zip(train_df["user_id"].values, train_df["job_id"].values):
        tr_user_pos.setdefault(int(cid), set()).add(int(jid))

    tr_with_neg = build_1to50_test_pool(
        train_df, tr_user_pos, train_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=10, seed=7
    )
    # 2. Build Train WITHOUT Negative Sampling (ONLY real history.csv interactions!)
    tr_real_only = filter_real_only(train_df, real_pairs, cand_map, job_map, u_vecs, j_vecs)
    va_real_only = filter_real_only(val_df, real_pairs, cand_map, job_map, u_vecs, j_vecs)

    # 3. Shared Val & Test 1:20 pools
    val_pool = build_1to50_test_pool(
        val_df, all_user_pos_jobs, active_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=NUM_EVAL_NEG, seed=123
    )
    test_pool = build_1to50_test_pool(
        test_df, all_user_pos_jobs, active_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=NUM_EVAL_NEG, seed=42
    )

    for d in (tr_with_neg, tr_real_only, va_real_only, val_pool, test_pool):
        d["bm25_score"] = compute_bm25_scores(train_df, d, cand_tokens, job_tokens)

    xgb_features = FEATURE_COLS + ["bm25_score"]

    # Stats on real-only train split (sessions with >= 2 rows that actually contribute LTR gradients)
    sess_sizes = tr_real_only.groupby("session_id").size()
    multi_row_sess = int((sess_sizes >= 2).sum())
    total_real_sess = int(len(sess_sizes))
    real_lbl_dist = {str(int(k)): int(v) for k, v in tr_real_only["label"].value_counts().sort_index().items()}

    print(
        f"  Real-only Train: {len(tr_real_only):,} rows | {total_real_sess:,} sessions "
        f"(chỉ {multi_row_sess:,} phiên >= 2 dòng = {multi_row_sess/max(total_real_sess,1)*100:.1f}%) | labels={real_lbl_dist}"
    )
    print(f"  With-Neg Train : {len(tr_with_neg):,} rows | {tr_with_neg['session_id'].nunique():,} sessions (100% >= 2 dòng)")

    # Train Model A: WITH Negative Sampling
    model_with_neg = train_xgb_ranker(tr_with_neg, val_pool, xgb_features)
    m_with_neg = compute_ranking_metrics(test_pool, model_with_neg.predict(test_pool[xgb_features]))

    # Train Model B: WITHOUT Negative Sampling (real-only history.csv)
    model_no_neg = train_xgb_ranker(tr_real_only, va_real_only, xgb_features)
    m_no_neg = compute_ranking_metrics(test_pool, model_no_neg.predict(test_pool[xgb_features]))

    if save_ckpt:
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        model_no_neg.save_model(str(MODEL_OUT))
        print(f"  ✓ Saved no-negative-sampling checkpoint to: {MODEL_OUT}")

    print(
        f"  [Có Negative Sampling]    Recall@5={m_with_neg['recall@5']:.4f} | Recall@10={m_with_neg['recall@10']:.4f} | "
        f"nDCG@5={m_with_neg['ndcg@5']:.4f} | nDCG@10={m_with_neg['ndcg@10']:.4f} | MRR={m_with_neg['mrr']:.4f}"
    )
    print(
        f"  [Bỏ Negative Sampling]    Recall@5={m_no_neg['recall@5']:.4f} | Recall@10={m_no_neg['recall@10']:.4f} | "
        f"nDCG@5={m_no_neg['ndcg@5']:.4f} | nDCG@10={m_no_neg['ndcg@10']:.4f} | MRR={m_no_neg['mrr']:.4f}"
    )
    diff_r5 = round(m_no_neg["recall@5"] - m_with_neg["recall@5"], 4)
    diff_n5 = round(m_no_neg["ndcg@5"] - m_with_neg["ndcg@5"], 4)
    print(f"  Delta (Bỏ Neg - Có Neg) : Recall@5={diff_r5:+.4f} | nDCG@5={diff_n5:+.4f}")

    return {
        "split_name": split_name,
        "real_only_train_stats": {
            "rows": int(len(tr_real_only)),
            "total_sessions": total_real_sess,
            "usable_ltr_sessions_ge2": multi_row_sess,
            "usable_ltr_sessions_pct": round(multi_row_sess / max(total_real_sess, 1) * 100.0, 2),
            "label_distribution": real_lbl_dist,
        },
        "with_neg_train_stats": {
            "rows": int(len(tr_with_neg)),
            "total_sessions": int(tr_with_neg["session_id"].nunique()),
        },
        "test_pool_rows": int(len(test_pool)),
        "test_pool_sessions": int(test_pool["session_id"].nunique()),
        "xgb_with_neg_sampling": m_with_neg,
        "xgb_without_neg_sampling": m_no_neg,
        "delta_no_neg_minus_with_neg": {
            k: round(m_no_neg[k] - m_with_neg[k], 4) for k in ("recall@5", "recall@10", "ndcg@5", "ndcg@10", "mrr")
        },
    }


def main():
    t0 = time.time()
    df = load_aligned_dataset()
    cand_map, job_map = load_entity_tables()
    cand_tokens, job_tokens = load_bm25_tokens()
    graph_data = torch.load(GRAPH_DATA_PATH, map_location="cpu", weights_only=False)
    u_vecs, j_vecs = precompute_bge_entity_vectors(graph_data)

    df_hist = pd.read_csv(DATASET_DIR / "history.csv", usecols=["candidate_id", "job_id"])
    real_pairs: Set[tuple] = set()
    all_user_pos_jobs: Dict[int, Set[int]] = {}
    for cid, jid in zip(df_hist["candidate_id"].values, df_hist["job_id"].values):
        c_i, j_i = int(cid), int(jid)
        real_pairs.add((c_i, j_i))
        all_user_pos_jobs.setdefault(c_i, set()).add(j_i)

    active_job_pool = np.array(graph_data["active_job_ids"], dtype=np.int64)

    tr_g, va_g, te_g = make_group_split(df)
    tr_t, va_t, te_t = make_chronological_split(df)

    res_group = run_ablation_split(
        "Session-Grouped Split (Pool 1:20)",
        tr_g, va_g, te_g, real_pairs, all_user_pos_jobs, active_job_pool,
        cand_map, job_map, u_vecs, j_vecs, cand_tokens, job_tokens,
        save_ckpt=True,
    )
    res_chrono = run_ablation_split(
        "Chronological Split (Pool 1:20)",
        tr_t, va_t, te_t, real_pairs, all_user_pos_jobs, active_job_pool,
        cand_map, job_map, u_vecs, j_vecs, cand_tokens, job_tokens,
        save_ckpt=False,
    )

    report = {
        "ablation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 2),
        "no_neg_checkpoint": str(MODEL_OUT),
        "session_grouped": res_group,
        "chronological": res_chrono,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Negative Sampling ablation report to: {OUT_JSON} ({report['runtime_sec']}s)")


if __name__ == "__main__":
    main()
