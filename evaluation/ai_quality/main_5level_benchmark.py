#!/usr/bin/env python3
"""Unified Main Benchmark (5-Level Clean Labels, Pool 1:20) for Occupify SE363.

Makes the 5-level clean relevance schema (Section 3.2 fix) the PRIMARY result across:
  - Part 1: 5-Stage Ablation (Most Popular -> BM25 -> bge-m3 -> + XGBoost -> + GNN)
  - Part 2: Direct delta vs old 4-level merged-label-0 XGBRanker (same Pool 1:20)
  - Part 3: Offer (label == 4) Class-Imbalance Study (Before vs After, same Pool 1:20)

5-level relevance labels (eliminating label-0 ambiguity):
  0 = Negative Sampling (unseen job)
  1 = Application Made (applied, stopped at round 1)
  2 = Qualification / Shortlist
  3 = Resume Sent / 1st Interview
  4 = 2nd-4th Interview / Offer Received / Offer Accepted

Outputs:
  - evaluation/results/main_5level_1to20_results.json
  - ml_training/models/best_xgb_ranker_5level.json
  - ml_training/models/best_xgb_ranker_5level_offer_tuned.json
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb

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
    zscore,
)
from evaluation.ai_quality.ablation_benchmark_1to50 import (
    load_entity_tables,
    precompute_bge_entity_vectors,
)
from evaluation.ai_quality.data_split_and_leakage_audit import (
    DATASET_DIR,
    load_aligned_dataset,
    make_chronological_split,
)
from ml_training.data_preprocessing import FEATURE_COLS
from ml_training.experiments.split_label0_ablation import (
    build_pool_with_5level_labels,
    eval_app_made_subset,
)
from ml_training.graph.model import TextInitRelationLightGCN, build_relation_matrices

NUM_EVAL_NEG = 20
MODEL_DIR = REPO_ROOT / "ml_training" / "models"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "main_5level_1to20_results.json"
DISCOUNTS = 1.0 / np.log2(np.arange(2, 64))

LABEL5_MAP = {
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


def train_and_score_gnn_5level(
    graph_data: Dict,
    train_real_df: pd.DataFrame,
    val_pool: pd.DataFrame,
    test_pool: pd.DataFrame,
    epochs: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Trains TextInitRelationLightGCN strictly on train real interactions with 5-level funnel weights."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = graph_data["meta"]
    num_users = meta["num_users"]
    num_jobs = meta["num_jobs"]
    num_skills = meta["num_skills"]
    num_roles = meta["num_roles"]

    uid_to_idx = {int(uid): i for i, uid in enumerate(graph_data["active_user_ids"])}
    jid_to_idx = {int(jid): i for i, jid in enumerate(graph_data["active_job_ids"])}

    # Progressive funnel weights aligned with 5-level schema (1=AppMade .. 4=Offer/Deep Interview)
    w_map = {1: 0.5, 2: 1.0, 3: 2.0, 4: 3.0}
    train_pos = train_real_df[train_real_df["label"] >= 1]
    train_interactions: List[Tuple[int, int, float, int]] = []
    for u_raw, j_raw, lbl in zip(
        train_pos["user_id"].values,
        train_pos["job_id"].values,
        train_pos["label"].values,
    ):
        ui = uid_to_idx.get(int(u_raw))
        ji = jid_to_idx.get(int(j_raw))
        if ui is not None and ji is not None:
            train_interactions.append((ui, ji, w_map.get(int(lbl), 1.0), 0))

    mats = build_relation_matrices(
        num_users=num_users,
        num_jobs=num_jobs,
        num_skills=num_skills,
        num_roles=num_roles,
        train_interactions=train_interactions,
        user_skills=graph_data["user_skills"],
        user_roles=graph_data["user_roles"],
        job_skills=graph_data["job_skills"],
        job_roles=graph_data["job_roles"],
        skill_idf=graph_data["skill_idf"],
        role_idf=graph_data["role_idf"],
        device=device,
    )

    model = TextInitRelationLightGCN(
        num_users=num_users,
        num_jobs=num_jobs,
        skill_text_emb=graph_data["skill_text_emb"],
        role_text_emb=graph_data["role_text_emb"],
        embed_dim=64,
        num_layers=2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    u_tr = np.array([x[0] for x in train_interactions], dtype=np.int64)
    j_tr = np.array([x[1] for x in train_interactions], dtype=np.int64)
    w_tr = np.array([x[2] for x in train_interactions], dtype=np.float32)

    rng = np.random.default_rng(seed)
    n_edges = len(u_tr)
    batch_size = 16384

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_edges)
        for start in range(0, n_edges, batch_size):
            idx = perm[start : start + batch_size]
            bu = torch.from_numpy(u_tr[idx]).to(device)
            bj_pos = torch.from_numpy(j_tr[idx]).to(device)
            bw = torch.from_numpy(w_tr[idx]).to(device)
            bj_neg = torch.randint(0, num_jobs, (len(idx),), device=device)

            u_e, j_e, _, _ = model.propagate(mats)
            loss = model.bpr_loss(u_e, j_e, bu, bj_pos, bj_neg, weights=bw, reg_lambda=1e-3)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        u_emb, j_emb, _, _ = model.propagate(mats)
        u_np = F.normalize(u_emb, dim=-1).cpu().numpy()
        j_np = F.normalize(j_emb, dim=-1).cpu().numpy()

    def score_df(df_part: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(df_part), dtype=np.float32)
        u_vals = df_part["user_id"].to_numpy()
        j_vals = df_part["job_id"].to_numpy()
        for k in range(len(df_part)):
            ui = uid_to_idx.get(int(u_vals[k]))
            ji = jid_to_idx.get(int(j_vals[k]))
            if ui is not None and ji is not None:
                out[k] = float(np.dot(u_np[ui], j_np[ji]))
        return out

    return score_df(val_pool), score_df(test_pool), round(time.time() - t0, 2)


def eval_5level_offer(df_eval: pd.DataFrame, preds: np.ndarray) -> Dict:
    """Evaluates Overall (rel>=1), High-Intent (rel>=3), and Offer/Deep-Interview (label==4)."""
    work = pd.DataFrame(
        {
            "session_id": df_eval["session_id"].values,
            "label": df_eval["label"].values,
            "pred": preds.astype(np.float64),
        }
    )
    overall_rows, hi_rows, offer_rows = [], [], []
    for _, grp in work.groupby("session_id", sort=False):
        labels = grp["label"].to_numpy()
        if len(labels) < 2 or labels.max() == 0:
            continue
        order = np.argsort(-grp["pred"].to_numpy())
        sorted_l = labels[order]
        ideal_l = np.sort(labels)[::-1]

        # Overall (rel >= 1 on 5-level graded labels)
        is_rel = (sorted_l >= 1).astype(np.int32)
        tot_rel = int(is_rel.sum())
        cum_rel = np.cumsum(is_rel)
        m_all = {}
        for k in (1, 3, 5, 10):
            sk, ik = sorted_l[:k], ideal_l[:k]
            dcg = float(np.sum((2.0 ** sk - 1.0) * DISCOUNTS[: len(sk)]))
            idcg = float(np.sum((2.0 ** ik - 1.0) * DISCOUNTS[: len(ik)]))
            m_all[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0
            h = int(cum_rel[min(k, len(cum_rel)) - 1])
            m_all[f"recall@{k}"] = h / tot_rel if tot_rel > 0 else 0.0
        m_all["mrr"] = 1.0 / (int(np.argmax(is_rel)) + 1)
        overall_rows.append(m_all)

        # High-Intent (label >= 3: Resume Sent / Interview / Offer)
        if (labels >= 3).any():
            is_hi = (sorted_l >= 3).astype(np.int32)
            tot_hi = int(is_hi.sum())
            cum_hi = np.cumsum(is_hi)
            ideal_hi = np.sort(is_hi)[::-1]
            m_hi = {}
            for k in (1, 3, 5):
                sk, ik = is_hi[:k], ideal_hi[:k]
                dcg = float(np.sum(sk * DISCOUNTS[: len(sk)]))
                idcg = float(np.sum(ik * DISCOUNTS[: len(ik)]))
                m_hi[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0
                m_hi[f"recall@{k}"] = int(cum_hi[min(k, len(cum_hi)) - 1]) / tot_hi
            m_hi["mrr"] = 1.0 / (int(np.argmax(is_hi)) + 1)
            hi_rows.append(m_hi)

        # Offer / 2nd-4th Interview (label == 4)
        if (labels == 4).any():
            is_off = (sorted_l == 4).astype(np.int32)
            tot_off = int(is_off.sum())
            cum_off = np.cumsum(is_off)
            ideal_off = np.sort(is_off)[::-1]
            m_off = {}
            for k in (1, 3, 5, 10):
                sk, ik = is_off[:k], ideal_off[:k]
                dcg = float(np.sum(sk * DISCOUNTS[: len(sk)]))
                idcg = float(np.sum(ik * DISCOUNTS[: len(ik)]))
                m_off[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0
                m_off[f"recall@{k}"] = int(cum_off[min(k, len(cum_off)) - 1]) / tot_off
            m_off["mrr"] = 1.0 / (int(np.argmax(is_off)) + 1)
            offer_rows.append(m_off)

    return {
        "overall_sessions": len(overall_rows),
        "high_intent_sessions": len(hi_rows),
        "offer_sessions": len(offer_rows),
        "overall": {k: round(float(v), 4) for k, v in pd.DataFrame(overall_rows).mean().to_dict().items()},
        "high_intent_ge3": {k: round(float(v), 4) for k, v in pd.DataFrame(hi_rows).mean().to_dict().items()},
        "offer_eq4": {k: round(float(v), 4) for k, v in pd.DataFrame(offer_rows).mean().to_dict().items()},
    }


def compute_5level_group_weights(df: pd.DataFrame, offer_w: float = 1.0, interview_w: float = 1.0) -> np.ndarray:
    grp_max = df.groupby("session_id", sort=False)["label"].max().to_numpy()
    w = np.ones(len(grp_max), dtype=np.float32)
    w[grp_max == 3] = interview_w
    w[grp_max == 4] = offer_w
    return w


def train_offer_variant_5level(
    tr_pool: pd.DataFrame,
    va_pool: pd.DataFrame,
    feature_cols: List[str],
    label_map: Optional[Dict[int, int]] = None,
    offer_w: float = 1.0,
    interview_w: float = 1.0,
    pair_method: str = "mean",
) -> xgb.XGBRanker:
    tr = tr_pool.sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)
    va = va_pool.sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)

    y_tr = tr["label"].map(label_map).to_numpy() if label_map else tr["label"].to_numpy()
    y_va = va["label"].map(label_map).to_numpy() if label_map else va["label"].to_numpy()
    grp_tr = tr.groupby("session_id", sort=False).size().to_numpy()
    grp_va = va.groupby("session_id", sort=False).size().to_numpy()

    sw = None
    if offer_w != 1.0 or interview_w != 1.0:
        sw = compute_5level_group_weights(tr, offer_w=offer_w, interview_w=interview_w)

    params = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@5",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "early_stopping_rounds": 30,
    }
    if pair_method == "topk":
        params["lambdarank_pair_method"] = "topk"
        params["lambdarank_num_pair_per_sample"] = 5

    ranker = xgb.XGBRanker(**params)
    ranker.fit(
        tr[feature_cols],
        y_tr,
        group=grp_tr,
        sample_weight=sw,
        eval_set=[(va[feature_cols], y_va)],
        eval_group=[grp_va],
        verbose=False,
    )
    return ranker


def run_split_pipeline(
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
    graph_data: Dict,
    run_offer_study: bool = False,
) -> Dict:
    print(f"\n{'=' * 74}")
    print(f"MAIN 5-LEVEL BENCHMARK (Pool 1:{NUM_EVAL_NEG}) — {split_name}")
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
    tr_dist = {str(int(k)): int(v) for k, v in tr_pool["label"].value_counts().sort_index().items()}
    print(
        f"Pools: Train(1:10)={len(tr_pool):,} | Val(1:{NUM_EVAL_NEG})={len(va_pool):,} | "
        f"Test(1:{NUM_EVAL_NEG})={len(te_pool):,} ({te_pool['session_id'].nunique():,} sessions, "
        f"avg {len(te_pool)/te_pool['session_id'].nunique():.1f} jobs/sess)"
    )
    print(f"Train(1:10) 5-level counts: {tr_dist}")

    # 5-stage ablation
    stages = {}
    rng = np.random.default_rng(42)
    stages["0_random_ref"] = compute_ranking_metrics(te_pool, rng.random(len(te_pool)), rel_threshold=1)

    # Train real rows with 5-level labels for Popularity & GNN
    train_real_rows = tr_pool[tr_pool["label"] >= 1][["user_id", "job_id", "label"]].copy()

    pop_counts = train_real_rows["job_id"].value_counts().to_dict()
    pop_scores = te_pool["job_id"].map(lambda j: float(pop_counts.get(int(j), 0))).to_numpy(dtype=np.float32)
    stages["1_most_popular"] = compute_ranking_metrics(te_pool, pop_scores, rel_threshold=1)

    stages["2_bm25"] = compute_ranking_metrics(te_pool, te_pool["bm25_score"].to_numpy(dtype=np.float32), rel_threshold=1)
    stages["3_bge_m3"] = compute_ranking_metrics(te_pool, te_pool["semantic_similarity"].to_numpy(dtype=np.float32), rel_threshold=1)

    # Stage 4: + XGBoost (5-level clean labels)
    xgb_5 = train_xgb_ranker(tr_pool, va_pool, xgb_features)
    xgb_va_preds = xgb_5.predict(va_pool[xgb_features])
    xgb_te_preds = xgb_5.predict(te_pool[xgb_features])
    stages["4_plus_xgboost"] = compute_ranking_metrics(te_pool, xgb_te_preds, rel_threshold=1)

    # Direct comparison vs OLD 4-level merged-label-0 XGBRanker on the EXACT same te_pool
    tr_4 = tr_pool.copy()
    va_4 = va_pool.copy()
    tr_4["label"] = tr_4["label_4level"]
    va_4["label"] = va_4["label_4level"]
    xgb_4 = train_xgb_ranker(tr_4, va_4, xgb_features)
    xgb4_te_preds = xgb_4.predict(te_pool[xgb_features])

    m4_all = compute_ranking_metrics(te_pool, xgb4_te_preds, rel_threshold=1)
    m4_app = eval_app_made_subset(te_pool, xgb4_te_preds)
    m5_app = eval_app_made_subset(te_pool, xgb_te_preds)

    # Stage 5: + GNN (5-level funnel-weighted LightGCN fused with XGBoost)
    print("  -> Training 5-level TextInitRelationLightGCN (50 epochs, train split only)...")
    gnn_va_preds, gnn_te_preds, gnn_sec = train_and_score_gnn_5level(
        graph_data, train_real_rows, va_pool, te_pool, epochs=50
    )
    gnn_only_m = compute_ranking_metrics(te_pool, gnn_te_preds, rel_threshold=1)

    xm, xs = float(np.mean(xgb_va_preds)), float(np.std(xgb_va_preds))
    gm, gs = float(np.mean(gnn_va_preds)), float(np.std(gnn_va_preds))
    x_va_z, g_va_z = zscore(xgb_va_preds, xm, xs), zscore(gnn_va_preds, gm, gs)
    x_te_z, g_te_z = zscore(xgb_te_preds, xm, xs), zscore(gnn_te_preds, gm, gs)

    best_alpha, best_val_ndcg10 = 0.5, -1.0
    for alpha in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        m_va = compute_ranking_metrics(va_pool, alpha * x_va_z + (1.0 - alpha) * g_va_z, rel_threshold=1)
        if m_va["ndcg@10"] > best_val_ndcg10:
            best_val_ndcg10 = m_va["ndcg@10"]
            best_alpha = alpha

    stage5_m = compute_ranking_metrics(te_pool, best_alpha * x_te_z + (1.0 - best_alpha) * g_te_z, rel_threshold=1)
    stage5_m["fusion_alpha_xgb"] = best_alpha
    stage5_m["gnn_train_sec"] = gnn_sec
    stage5_m["gnn_standalone_ndcg@5"] = gnn_only_m["ndcg@5"]
    stages["5_plus_gnn"] = stage5_m

    for k, label in [
        ("0_random_ref", "[0] Random (ref)"),
        ("1_most_popular", "[1] Phổ biến nhất"),
        ("2_bm25", "[2] BM25"),
        ("3_bge_m3", "[3] bge-m3"),
        ("4_plus_xgboost", "[4] + XGBoost (5-lvl)"),
        ("5_plus_gnn", f"[5] + GNN (a={best_alpha})"),
    ]:
        m = stages[k]
        print(f"  {label:<22}: R@5={m['recall@5']:.4f} | R@10={m['recall@10']:.4f} | nDCG@5={m['ndcg@5']:.4f} | nDCG@10={m['ndcg@10']:.4f}")
    print(
        f"  [GNN standalone]      : R@5={gnn_only_m['recall@5']:.4f} | R@10={gnn_only_m['recall@10']:.4f} | "
        f"nDCG@5={gnn_only_m['ndcg@5']:.4f} | nDCG@10={gnn_only_m['ndcg@10']:.4f} ({gnn_sec}s)"
    )
    print(
        f"  [5-lvl vs 4-lvl XGB]  : All R@5 {m4_all['recall@5']:.4f}->{stages['4_plus_xgboost']['recall@5']:.4f} "
        f"({stages['4_plus_xgboost']['recall@5']-m4_all['recall@5']:+.4f}) | "
        f"All nDCG@5 {m4_all['ndcg@5']:.4f}->{stages['4_plus_xgboost']['ndcg@5']:.4f} "
        f"({stages['4_plus_xgboost']['ndcg@5']-m4_all['ndcg@5']:+.4f}) | "
        f"AppMade R@5 {m4_app['recall@5']:.4f}->{m5_app['recall@5']:.4f} "
        f"({m5_app['recall@5']-m4_app['recall@5']:+.4f}) | "
        f"AppMade nDCG@5 {m4_app['ndcg@5']:.4f}->{m5_app['ndcg@5']:.4f} "
        f"({m5_app['ndcg@5']-m4_app['ndcg@5']:+.4f})"
    )

    out = {
        "split_name": split_name,
        "train_5level_distribution": tr_dist,
        "test_pool_rows": int(len(te_pool)),
        "test_pool_sessions": int(te_pool["session_id"].nunique()),
        "avg_candidates_per_session": round(len(te_pool) / max(te_pool["session_id"].nunique(), 1), 2),
        "stages": stages,
        "gnn_standalone_test": gnn_only_m,
        "improvement_vs_old_4level_xgb": {
            "before_4level_all": m4_all,
            "after_5level_all": stages["4_plus_xgboost"],
            "before_4level_app_made": m4_app,
            "after_5level_app_made": m5_app,
            "delta_all_recall@5": round(stages["4_plus_xgboost"]["recall@5"] - m4_all["recall@5"], 4),
            "delta_all_ndcg@5": round(stages["4_plus_xgboost"]["ndcg@5"] - m4_all["ndcg@5"], 4),
            "delta_app_made_recall@5": round(m5_app["recall@5"] - m4_app["recall@5"], 4),
            "delta_app_made_ndcg@5": round(m5_app["ndcg@5"] - m4_app["ndcg@5"], 4),
            "delta_app_made_mrr": round(m5_app["mrr"] - m4_app["mrr"], 4),
        },
    }

    if run_offer_study:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        main_ckpt = MODEL_DIR / "best_xgb_ranker_5level.json"
        xgb_5.save_model(str(main_ckpt))

        print(f"\n--- OFFER CLASS-IMBALANCE STUDY (5-level, label==4) ON {split_name} ---")
        experiments = [
            ("before_baseline", "Trước: Baseline XGBRanker (5 mức)", dict(label_map=None, offer_w=1.0, interview_w=1.0, pair_method="mean")),
            ("after_group_weight_3x", "Sau 1: Trọng số nhóm Offer (3x)", dict(label_map=None, offer_w=3.0, interview_w=1.5, pair_method="topk")),
            ("after_group_weight_5x", "Sau 2: Trọng số nhóm Offer (5x)", dict(label_map=None, offer_w=5.0, interview_w=2.0, pair_method="topk")),
            ("after_gain_mapping", "Sau 3: Gain Mapping {0,1,2,4,8}", dict(label_map={0: 0, 1: 1, 2: 2, 3: 4, 4: 8}, offer_w=1.0, interview_w=1.0, pair_method="topk")),
            ("after_merge_interview_offer", "Sau 4: Gộp Interview + Offer (3+4->3)", dict(label_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 3}, offer_w=1.0, interview_w=1.0, pair_method="topk")),
            ("after_combined_weight_gain", "Sau 5: Trọng số (3x) + Gain {0,1,2,4,8}", dict(label_map={0: 0, 1: 1, 2: 2, 3: 4, 4: 8}, offer_w=3.0, interview_w=1.5, pair_method="topk")),
        ]
        offer_res = {}
        best_key, best_val_score, best_model = None, -1.0, None
        for key, desc, cfg in experiments:
            mdl = xgb_5 if key == "before_baseline" else train_offer_variant_5level(tr_pool, va_pool, xgb_features, **cfg)
            val_m = eval_5level_offer(va_pool, mdl.predict(va_pool[xgb_features]))
            test_m = eval_5level_offer(te_pool, mdl.predict(te_pool[xgb_features]))
            offer_res[key] = {"description": desc, "config": cfg, "val": val_m, "test": test_m}

            ov, of = test_m["overall"], test_m["offer_eq4"]
            print(
                f"  [{desc:<38}] All R@5={ov['recall@5']:.4f} nDCG@5={ov['ndcg@5']:.4f} | "
                f"Offer({test_m['offer_sessions']}p) R@5={of['recall@5']:.4f} nDCG@5={of['ndcg@5']:.4f} MRR={of['mrr']:.4f}"
            )
            if key != "before_baseline":
                v_sc = 0.4 * val_m["offer_eq4"]["ndcg@5"] + 0.3 * val_m["offer_eq4"]["recall@5"] + 0.3 * val_m["overall"]["ndcg@5"]
                if v_sc > best_val_score:
                    best_val_score = v_sc
                    best_key = key
                    best_model = mdl

        tuned_ckpt = MODEL_DIR / "best_xgb_ranker_5level_offer_tuned.json"
        if best_model is not None:
            best_model.save_model(str(tuned_ckpt))

        base_t = offer_res["before_baseline"]["test"]
        best_t = offer_res[best_key]["test"]
        out["offer_imbalance_study"] = {
            "main_5level_checkpoint": str(main_ckpt),
            "offer_tuned_checkpoint": str(tuned_ckpt),
            "best_strategy_key": best_key,
            "best_strategy_description": offer_res[best_key]["description"],
            "deltas_best_minus_baseline": {
                "overall_recall@5": round(best_t["overall"]["recall@5"] - base_t["overall"]["recall@5"], 4),
                "overall_ndcg@5": round(best_t["overall"]["ndcg@5"] - base_t["overall"]["ndcg@5"], 4),
                "offer_recall@5": round(best_t["offer_eq4"]["recall@5"] - base_t["offer_eq4"]["recall@5"], 4),
                "offer_ndcg@5": round(best_t["offer_eq4"]["ndcg@5"] - base_t["offer_eq4"]["ndcg@5"], 4),
                "offer_mrr": round(best_t["offer_eq4"]["mrr"] - base_t["offer_eq4"]["mrr"], 4),
            },
            "experiments": offer_res,
        }
        print(f"  ✓ Best Offer strategy (Val): {offer_res[best_key]['description']}")
        print(f"  ✓ Saved checkpoints: {main_ckpt.name}, {tuned_ckpt.name}")

    return out


def main():
    t0 = time.time()
    df = load_aligned_dataset()
    cand_map, job_map = load_entity_tables()
    cand_tokens, job_tokens = load_bm25_tokens()
    graph_data = torch.load(GRAPH_DATA_PATH, map_location="cpu", weights_only=False)
    u_vecs, j_vecs = precompute_bge_entity_vectors(graph_data)

    df_hist = pd.read_csv(DATASET_DIR / "history.csv", usecols=["candidate_id", "job_id", "last_stage_reached"])
    real_pair_to_5level: Dict[tuple, int] = {}
    all_user_real_jobs: Dict[int, Set[int]] = {}
    for cid, jid, stage in zip(df_hist["candidate_id"].values, df_hist["job_id"].values, df_hist["last_stage_reached"].values):
        key = (int(cid), int(jid))
        lbl = LABEL5_MAP.get(str(stage), 2)
        if key not in real_pair_to_5level or lbl > real_pair_to_5level[key]:
            real_pair_to_5level[key] = lbl
        all_user_real_jobs.setdefault(int(cid), set()).add(int(jid))

    active_job_pool = np.array(graph_data["active_job_ids"], dtype=np.int64)
    tr_t, va_t, te_t = make_chronological_split(df)

    res_chrono = run_split_pipeline(
        "Chronological Split (70/15/15, 5-level)",
        tr_t, va_t, te_t, real_pair_to_5level, all_user_real_jobs, active_job_pool,
        cand_map, job_map, u_vecs, j_vecs, cand_tokens, job_tokens, graph_data,
        run_offer_study=True,
    )

    report = {
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 2),
        "label_schema": {
            "0": "Negative Sampling (unseen job)",
            "1": "Application Made (stopped round 1)",
            "2": "Qualification / Shortlist",
            "3": "Resume Sent / 1st Interview",
            "4": "2nd-4th Interview / Offer Received / Offer Accepted",
        },
        "chronological": res_chrono,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved unified 5-level main results to: {OUT_JSON} ({report['runtime_sec']}s)")


if __name__ == "__main__":
    main()
