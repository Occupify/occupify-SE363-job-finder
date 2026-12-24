#!/usr/bin/env python3
"""[Section 3.2 Fix] Ablation: Separating Label 0 into 5 Clean Relevance Levels {0, 1, 2, 3, 4}.

Reviewer feedback (Section 3.2):
  "Nhãn 0 trộn hai ý nghĩa: vừa là 'đã nộp nhưng dừng ở vòng đầu' (Application Made),
   vừa là mẫu âm lấy ngẫu nhiên (Negative Sampling). Cách sửa: Tách thành hai mức."

Compares on the EXACT SAME 1:20 Test Pools (Session-Grouped & Chronological):
  - BEFORE (4 levels {0, 1, 2, 3}): Application Made & Negative Sampling merged into label=0
  - AFTER  (5 levels {0, 1, 2, 3, 4}):
      0 = Negative Sampling (unseen job)
      1 = Application Made (applied, stopped at round 1)
      2 = Qualification / Shortlist
      3 = Resume Sent / 1st Interview
      4 = 2nd-4th Interview / Offer Received / Offer Accepted

Saves:
  - ml_training/models/xgb_ranker_5level_clean_label0.json
  - evaluation/results/split_label0_ablation_1to20.json
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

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
MODEL_OUT = REPO_ROOT / "ml_training" / "models" / "xgb_ranker_5level_clean_label0.json"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "split_label0_ablation_1to20.json"


def build_pool_with_5level_labels(
    df_split: pd.DataFrame,
    real_pair_to_5level: Dict[tuple, int],
    all_user_real_jobs: Dict[int, Set[int]],
    job_pool: np.ndarray,
    cand_map: Dict[int, dict],
    job_map: Dict[int, dict],
    u_vecs: Dict[int, np.ndarray],
    j_vecs: Dict[int, np.ndarray],
    num_neg: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Builds a candidate pool keeping ALL real history.csv interactions (including Application Made = 1)
    plus `num_neg` unseen negative jobs (label = 0) per session."""
    rng = np.random.default_rng(seed)
    n_pool = len(job_pool)

    # Filter to real interactions in this split
    real_rows = df_split[
        [(int(u), int(j)) in real_pair_to_5level for u, j in zip(df_split["user_id"].values, df_split["job_id"].values)]
    ]

    sessions: List[str] = []
    uids: List[int] = []
    jids: List[int] = []
    labels_5: List[int] = []
    labels_4: List[int] = []

    for sess_id, grp in real_rows.groupby("session_id", sort=False):
        uid = int(grp["user_id"].iloc[0])
        seen = all_user_real_jobs.get(uid, set())

        for jid in grp["job_id"].values:
            j_int = int(jid)
            l5 = real_pair_to_5level[(uid, j_int)]
            l4 = max(l5 - 1, 0)  # Old 4-level merged Application Made (1) -> 0
            sessions.append(sess_id)
            uids.append(uid)
            jids.append(j_int)
            labels_5.append(l5)
            labels_4.append(l4)

        negs: List[int] = []
        neg_set: Set[int] = set()
        while len(negs) < num_neg:
            cand_js = job_pool[rng.integers(0, n_pool, size=num_neg * 2)]
            for cj in cand_js:
                cj_int = int(cj)
                if cj_int not in seen and cj_int not in neg_set:
                    neg_set.add(cj_int)
                    negs.append(cj_int)
                    if len(negs) == num_neg:
                        break
        for nj in negs:
            sessions.append(sess_id)
            uids.append(uid)
            jids.append(nj)
            labels_5.append(0)
            labels_4.append(0)

    df_out = build_features_for_pairs(
        sessions=sessions,
        user_ids=np.array(uids, dtype=np.int64),
        job_ids=np.array(jids, dtype=np.int64),
        labels=np.array(labels_5, dtype=np.int32),
        cand_map=cand_map,
        job_map=job_map,
        u_vecs=u_vecs,
        j_vecs=j_vecs,
    )
    df_out["label_4level"] = np.array(labels_4, dtype=np.int32)
    return df_out


def eval_app_made_subset(test_pool: pd.DataFrame, scores: np.ndarray) -> dict:
    """Evaluates ranking quality specifically on sessions containing Application Made (label == 1)."""
    app_sess = set(test_pool.loc[test_pool["label"] == 1, "session_id"].unique())
    mask = test_pool["session_id"].isin(app_sess).to_numpy()
    sub = test_pool.loc[mask].reset_index(drop=True)
    sub_scores = scores[mask]
    m = compute_ranking_metrics(sub, sub_scores, rel_threshold=1)
    m["sessions"] = len(app_sess)
    return m


def run_split(
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    real_pair_to_5level: Dict[tuple, int],
    all_user_real_jobs: Dict[int, Set[int]],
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
    print(f"SECTION 3.2 ABLATION (4-LEVEL MERGED vs 5-LEVEL CLEAN) — {split_name}")
    print(f"{'=' * 74}")

    train_job_pool = train_df["job_id"].unique().astype(np.int64)
    tr_user_real: Dict[int, Set[int]] = {}
    for cid, jid in zip(train_df["user_id"].values, train_df["job_id"].values):
        tr_user_real.setdefault(int(cid), set()).add(int(jid))

    tr_pool = build_pool_with_5level_labels(
        train_df, real_pair_to_5level, tr_user_real, train_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=10, seed=7
    )
    va_pool = build_pool_with_5level_labels(
        val_df, real_pair_to_5level, all_user_real_jobs, active_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=NUM_EVAL_NEG, seed=123
    )
    te_pool = build_pool_with_5level_labels(
        test_df, real_pair_to_5level, all_user_real_jobs, active_job_pool, cand_map, job_map, u_vecs, j_vecs, num_neg=NUM_EVAL_NEG, seed=42
    )

    for d in (tr_pool, va_pool, te_pool):
        d["bm25_score"] = compute_bm25_scores(train_df, d, cand_tokens, job_tokens)

    xgb_features = FEATURE_COLS + ["bm25_score"]
    l5_dist = {str(int(k)): int(v) for k, v in tr_pool["label"].value_counts().sort_index().items()}
    print(f"  Train(1:10) 5-level counts: {l5_dist}")

    # BEFORE: Train with old 4-level merged labels (Application Made merged into 0)
    tr_4 = tr_pool.copy()
    va_4 = va_pool.copy()
    tr_4["label"] = tr_4["label_4level"]
    va_4["label"] = va_4["label_4level"]
    model_4 = train_xgb_ranker(tr_4, va_4, xgb_features)
    preds_4 = model_4.predict(te_pool[xgb_features])

    # AFTER: Train with clean 5-level labels (0=NegSample, 1=Application Made, 2=Shortlist/Qual, 3=Interview, 4=Offer)
    model_5 = train_xgb_ranker(tr_pool, va_pool, xgb_features)
    preds_5 = model_5.predict(te_pool[xgb_features])

    if save_ckpt:
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        model_5.save_model(str(MODEL_OUT))
        print(f"  ✓ Saved 5-level checkpoint to: {MODEL_OUT}")

    # Evaluate BOTH on clean 5-level ground truth (all sessions + Application Made sessions)
    m4_all = compute_ranking_metrics(te_pool, preds_4, rel_threshold=1)
    m5_all = compute_ranking_metrics(te_pool, preds_5, rel_threshold=1)

    m4_app = eval_app_made_subset(te_pool, preds_4)
    m5_app = eval_app_made_subset(te_pool, preds_5)

    # Also evaluate on rel >= 2 (pass CV screening: Qualification/Shortlist/Interview/Offer)
    m4_pass = compute_ranking_metrics(te_pool, preds_4, rel_threshold=2)
    m5_pass = compute_ranking_metrics(te_pool, preds_5, rel_threshold=2)

    print(
        f"  [Trước: 4 mức trộn nhãn 0] All(>=1): R@5={m4_all['recall@5']:.4f} nDCG@5={m4_all['ndcg@5']:.4f} | "
        f"AppMade({m4_app['sessions']}p): R@5={m4_app['recall@5']:.4f} nDCG@5={m4_app['ndcg@5']:.4f} MRR={m4_app['mrr']:.4f}"
    )
    print(
        f"  [Sau  : 5 mức tách nhãn 0] All(>=1): R@5={m5_all['recall@5']:.4f} nDCG@5={m5_all['ndcg@5']:.4f} | "
        f"AppMade({m5_app['sessions']}p): R@5={m5_app['recall@5']:.4f} nDCG@5={m5_app['ndcg@5']:.4f} MRR={m5_app['mrr']:.4f}"
    )
    print(
        f"  Delta (5 mức - 4 mức)     All nDCG@5={m5_all['ndcg@5']-m4_all['ndcg@5']:+.4f} | "
        f"AppMade R@5={m5_app['recall@5']-m4_app['recall@5']:+.4f} | AppMade nDCG@5={m5_app['ndcg@5']-m4_app['ndcg@5']:+.4f}"
    )

    return {
        "split_name": split_name,
        "train_5level_distribution": l5_dist,
        "test_sessions": int(te_pool["session_id"].nunique()),
        "before_4level_merged": {
            "all_real_ge1": m4_all,
            "pass_cv_ge2": m4_pass,
            "app_made_sessions": m4_app,
        },
        "after_5level_separated": {
            "all_real_ge1": m5_all,
            "pass_cv_ge2": m5_pass,
            "app_made_sessions": m5_app,
        },
        "deltas_after_minus_before": {
            "all_recall@5": round(m5_all["recall@5"] - m4_all["recall@5"], 4),
            "all_ndcg@5": round(m5_all["ndcg@5"] - m4_all["ndcg@5"], 4),
            "app_made_recall@5": round(m5_app["recall@5"] - m4_app["recall@5"], 4),
            "app_made_ndcg@5": round(m5_app["ndcg@5"] - m4_app["ndcg@5"], 4),
            "app_made_mrr": round(m5_app["mrr"] - m4_app["mrr"], 4),
        },
    }


def main():
    t0 = time.time()
    df = load_aligned_dataset()
    cand_map, job_map = load_entity_tables()
    cand_tokens, job_tokens = load_bm25_tokens()
    graph_data = torch.load(GRAPH_DATA_PATH, map_location="cpu", weights_only=False)
    u_vecs, j_vecs = precompute_bge_entity_vectors(graph_data)

    # Exact 5-level mapping from history.csv
    label5_map = {
        "Application Made": 1,
        "Qualification": 2,
        "Shortlist": 2,
        "Resume Sent": 3,
        "1st Interview": 3,
        "2nd Interview": 4,
        "3rd Interview": 4,
        "4th Interview": 4,
        "Offer Received": 4,
        "Offer Accepted": 4,
    }
    df_hist = pd.read_csv(DATASET_DIR / "history.csv", usecols=["candidate_id", "job_id", "last_stage_reached"])
    real_pair_to_5level: Dict[tuple, int] = {}
    all_user_real_jobs: Dict[int, Set[int]] = {}
    for cid, jid, stage in zip(df_hist["candidate_id"].values, df_hist["job_id"].values, df_hist["last_stage_reached"].values):
        key = (int(cid), int(jid))
        lbl = label5_map.get(str(stage), 2)
        if key not in real_pair_to_5level or lbl > real_pair_to_5level[key]:
            real_pair_to_5level[key] = lbl
        all_user_real_jobs.setdefault(int(cid), set()).add(int(jid))

    # Full dataset 5-level counts (unique real pairs + 41,308 negative samples)
    real_counts = pd.Series(list(real_pair_to_5level.values())).value_counts().sort_index().to_dict()
    print("Unique real pairs 5-level counts:", {int(k): int(v) for k, v in real_counts.items()})

    active_job_pool = np.array(graph_data["active_job_ids"], dtype=np.int64)
    tr_g, va_g, te_g = make_group_split(df)
    tr_t, va_t, te_t = make_chronological_split(df)

    res_group = run_split(
        "Session-Grouped Split (Pool 1:20)",
        tr_g, va_g, te_g, real_pair_to_5level, all_user_real_jobs, active_job_pool,
        cand_map, job_map, u_vecs, j_vecs, cand_tokens, job_tokens, save_ckpt=True,
    )
    res_chrono = run_split(
        "Chronological Split (Pool 1:20)",
        tr_t, va_t, te_t, real_pair_to_5level, all_user_real_jobs, active_job_pool,
        cand_map, job_map, u_vecs, j_vecs, cand_tokens, job_tokens, save_ckpt=False,
    )

    report = {
        "ablation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 2),
        "checkpoint_5level": str(MODEL_OUT),
        "unique_real_pairs_5level_counts": {str(int(k)): int(v) for k, v in real_counts.items()},
        "session_grouped": res_group,
        "chronological": res_chrono,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Section 3.2 5-level ablation report to: {OUT_JSON} ({report['runtime_sec']}s)")


if __name__ == "__main__":
    main()
