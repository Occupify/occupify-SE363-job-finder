#!/usr/bin/env python3
"""[Part 1] Unified 5-Stage Ablation Benchmark for Occupify SE363.

Evaluates 5 progressive recommendation stages on the EXACT SAME test split & candidate pool:
  1. Phổ biến nhất (Most Popular - Train-only interaction frequency)
  2. BM25 (BM25Okapi over job & candidate skills/roles/level, Train-only IDF)
  3. bge-m3 (BAAI/bge-m3 dense semantic cosine similarity)
  4. + XGBoost (Stage-2 XGBRanker LambdaMART on 23 features incl. bge-m3)
  5. + GNN (+ Text-Init Relation-Weighted LightGCN trained strictly on Train split)

Runs on BOTH:
  - Session-Grouped Split (70/15/15 GroupShuffleSplit, matching ml_training/dataset/test.csv)
  - Chronological Split (70/15/15 Time-ordered by session start date, zero future leakage)

Outputs:
  - evaluation/results/ablation_5stage_metrics.json
"""

import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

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

from evaluation.ai_quality.data_split_and_leakage_audit import (
    DATASET_DIR,
    load_aligned_dataset,
    make_chronological_split,
    make_group_split,
)
from ml_training.data_preprocessing import FEATURE_COLS
from ml_training.graph.model import TextInitRelationLightGCN, build_relation_matrices

GRAPH_DATA_PATH = REPO_ROOT / "ml_training" / "graph" / "artifacts" / "graph_data.pt"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "ablation_5stage_metrics.json"
DISCOUNTS = 1.0 / np.log2(np.arange(2, 64))

TEXT_FIELDS_JOB = [
    "skills",
    "llm_hard_skills",
    "llm_tools_technologies",
    "llm_programming_languages",
    "job_category",
    "llm_job_category",
    "expertise_area",
    "llm_expertise_area",
    "llm_seniority_level",
]
TEXT_FIELDS_CAND = [
    "skills",
    "llm_hard_skills",
    "llm_tools_technologies",
    "llm_programming_languages",
    "job_category",
    "llm_job_category",
    "expertise_area",
    "llm_expertise_area",
    "llm_seniority_level",
]


def tokenize_row(row: pd.Series, cols: List[str]) -> List[str]:
    tokens: List[str] = []
    for c in cols:
        val = row.get(c)
        if pd.notna(val) and isinstance(val, str):
            for part in re.split(r"[;,|\s/]+", val.lower()):
                tok = part.strip()
                if tok and not tok.startswith("_rare"):
                    tokens.append(tok)
    return tokens


def load_bm25_tokens() -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    df_jobs = pd.read_csv(DATASET_DIR / "jobs.csv", usecols=["job_id"] + TEXT_FIELDS_JOB)
    df_cands = pd.read_csv(DATASET_DIR / "candidates.csv", usecols=["candidate_id"] + TEXT_FIELDS_CAND)

    job_tokens = {
        int(row["job_id"]): tokenize_row(row, TEXT_FIELDS_JOB)
        for _, row in df_jobs.iterrows()
    }
    cand_tokens = {
        int(row["candidate_id"]): tokenize_row(row, TEXT_FIELDS_CAND)
        for _, row in df_cands.iterrows()
    }
    return cand_tokens, job_tokens


def compute_bm25_scores(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cand_tokens: Dict[int, List[str]],
    job_tokens: Dict[int, List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Computes BM25Okapi scores with IDF fit strictly on jobs seen in train_df."""
    train_job_ids = train_df["job_id"].unique()
    n_docs = len(train_job_ids)
    df_counts: Counter = Counter()
    total_len = 0

    for jid in train_job_ids:
        toks = job_tokens.get(int(jid), [])
        total_len += len(toks)
        for t in set(toks):
            df_counts[t] += 1

    avgdl = max(total_len / max(n_docs, 1), 1.0)
    idf = {
        t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for t, freq in df_counts.items()
    }
    default_idf = math.log((n_docs + 0.5) / 0.5 + 1.0)

    # Precompute term frequency dicts for eval jobs
    eval_job_ids = eval_df["job_id"].unique()
    job_tf = {int(jid): Counter(job_tokens.get(int(jid), [])) for jid in eval_job_ids}
    job_dl = {int(jid): len(job_tokens.get(int(jid), [])) for jid in eval_job_ids}

    scores = np.zeros(len(eval_df), dtype=np.float32)
    u_arr = eval_df["user_id"].to_numpy()
    j_arr = eval_df["job_id"].to_numpy()

    for idx in range(len(eval_df)):
        q_toks = cand_tokens.get(int(u_arr[idx]), [])
        if not q_toks:
            continue
        jid = int(j_arr[idx])
        tf_map = job_tf.get(jid)
        if not tf_map:
            continue
        dl = job_dl[jid]
        norm = k1 * (1.0 - b + b * (dl / avgdl))
        s = 0.0
        for qt in set(q_toks):
            tf = tf_map.get(qt, 0)
            if tf > 0:
                s += idf.get(qt, default_idf) * (tf * (k1 + 1.0)) / (tf + norm)
        scores[idx] = s
    return scores


def compute_ranking_metrics(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    rel_threshold: int = 1,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes Recall@1/3/5/10, nDCG@1/3/5/10, and MRR per session (deterministic tie-break)."""
    rng = np.random.default_rng(seed)
    # Tiny deterministic jitter breaks exact ties without affecting non-tied order
    tie_break = rng.uniform(0.0, 1e-9, size=len(scores))

    eval_work = pd.DataFrame(
        {
            "session_id": df_eval["session_id"].values,
            "label": df_eval["label"].values,
            "score": scores.astype(np.float64) + tie_break,
        }
    )

    rows_metrics = []
    for _, grp in eval_work.groupby("session_id", sort=False):
        labels = grp["label"].to_numpy()
        if len(labels) < 2 or labels.max() == 0:
            continue

        order = np.argsort(-grp["score"].to_numpy())
        sorted_labels = labels[order]
        ideal_labels = np.sort(labels)[::-1]

        is_rel = (sorted_labels >= rel_threshold).astype(np.int32)
        total_rel = int(is_rel.sum())
        cum_hits = np.cumsum(is_rel)

        m = {}
        for k in (1, 3, 5, 10):
            sk = sorted_labels[:k]
            ik = ideal_labels[:k]
            dcg = float(np.sum((2.0 ** sk - 1.0) * DISCOUNTS[: len(sk)]))
            idcg = float(np.sum((2.0 ** ik - 1.0) * DISCOUNTS[: len(ik)]))
            m[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0

            h = int(cum_hits[min(k, len(cum_hits)) - 1]) if len(cum_hits) > 0 else 0
            m[f"recall@{k}"] = (h / total_rel) if total_rel > 0 else 0.0

        first_rel = int(np.argmax(is_rel)) if total_rel > 0 else -1
        m["mrr"] = (1.0 / (first_rel + 1)) if total_rel > 0 else 0.0
        rows_metrics.append(m)

    mean_m = pd.DataFrame(rows_metrics).mean().to_dict()
    return {k: round(float(v), 4) for k, v in mean_m.items()}


def train_xgb_ranker(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
) -> xgb.XGBRanker:
    # Shuffle rows first so positives are not biased to index 0 within a session (prevents iter-0 tie bias)
    tr = train_df.sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)
    va = val_df.sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)

    grp_tr = tr.groupby("session_id", sort=False).size().to_numpy()
    grp_va = va.groupby("session_id", sort=False).size().to_numpy()

    ranker = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@5",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=30,
    )
    ranker.fit(
        tr[feature_cols],
        tr["label"],
        group=grp_tr,
        eval_set=[(va[feature_cols], va["label"])],
        eval_group=[grp_va],
        verbose=False,
    )
    return ranker


def train_and_score_gnn(
    graph_data: Dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Trains TextInitRelationLightGCN strictly on train_df positive edges (zero test leakage)."""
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

    # Build train-only interaction edges strictly from train_df (label >= 1)
    weight_map = {1: 1.0, 2: 2.0, 3: 3.0}
    train_pos = train_df[train_df["label"] >= 1]
    train_interactions: List[Tuple[int, int, float, int]] = []
    pos_set = set()
    for u_raw, j_raw, lbl in zip(
        train_pos["user_id"].values,
        train_pos["job_id"].values,
        train_pos["label"].values,
    ):
        u_i = uid_to_idx.get(int(u_raw))
        j_i = jid_to_idx.get(int(j_raw))
        if u_i is not None and j_i is not None:
            train_interactions.append((u_i, j_i, weight_map.get(int(lbl), 1.0), 0))
            pos_set.add((u_i, j_i))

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

    s_tr = score_df(train_df)
    s_va = score_df(val_df)
    s_te = score_df(test_df)
    return s_tr, s_va, s_te, round(time.time() - t0, 2)


def zscore(arr: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (arr - mean) / max(std, 1e-8)


def run_ablation_on_split(
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cand_tokens: Dict[int, List[str]],
    job_tokens: Dict[int, List[str]],
    graph_data: Dict,
) -> Dict:
    print(f"\n{'=' * 72}")
    print(f"RUNNING 5-STAGE ABLATION ON: {split_name}")
    print(f"Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,} ({test_df['session_id'].nunique():,} sessions)")
    print(f"{'=' * 72}")

    results = {}

    # Stage 1: Most Popular (Train-only positive frequency)
    pop_counts = train_df[train_df["label"] >= 1]["job_id"].value_counts().to_dict()
    pop_scores_test = test_df["job_id"].map(lambda j: float(pop_counts.get(int(j), 0))).to_numpy(dtype=np.float32)
    results["1_most_popular"] = compute_ranking_metrics(test_df, pop_scores_test)
    print(f"  [1] Phổ biến nhất : nDCG@5={results['1_most_popular']['ndcg@5']:.4f} | nDCG@10={results['1_most_popular']['ndcg@10']:.4f} | Recall@5={results['1_most_popular']['recall@5']:.4f} | Recall@10={results['1_most_popular']['recall@10']:.4f}")

    # Stage 2: BM25 (Train-only IDF)
    bm25_scores_test = compute_bm25_scores(train_df, test_df, cand_tokens, job_tokens)
    results["2_bm25"] = compute_ranking_metrics(test_df, bm25_scores_test)
    print(f"  [2] BM25          : nDCG@5={results['2_bm25']['ndcg@5']:.4f} | nDCG@10={results['2_bm25']['ndcg@10']:.4f} | Recall@5={results['2_bm25']['recall@5']:.4f} | Recall@10={results['2_bm25']['recall@10']:.4f}")

    # Stage 3: bge-m3 (Zero-shot dense semantic similarity)
    bge_scores_test = test_df["semantic_similarity"].to_numpy(dtype=np.float32)
    results["3_bge_m3"] = compute_ranking_metrics(test_df, bge_scores_test)
    print(f"  [3] bge-m3        : nDCG@5={results['3_bge_m3']['ndcg@5']:.4f} | nDCG@10={results['3_bge_m3']['ndcg@10']:.4f} | Recall@5={results['3_bge_m3']['recall@5']:.4f} | Recall@10={results['3_bge_m3']['recall@10']:.4f}")

    # Stage 4: + XGBoost (Stage-2 LTR on 23 features)
    xgb_model = train_xgb_ranker(train_df, val_df, FEATURE_COLS)
    xgb_scores_val = xgb_model.predict(val_df[FEATURE_COLS])
    xgb_scores_test = xgb_model.predict(test_df[FEATURE_COLS])
    results["4_plus_xgboost"] = compute_ranking_metrics(test_df, xgb_scores_test)
    print(f"  [4] + XGBoost     : nDCG@5={results['4_plus_xgboost']['ndcg@5']:.4f} | nDCG@10={results['4_plus_xgboost']['ndcg@10']:.4f} | Recall@5={results['4_plus_xgboost']['recall@5']:.4f} | Recall@10={results['4_plus_xgboost']['recall@10']:.4f}")

    # Stage 5: + GNN (Train-only TextInitRelationLightGCN fused with XGBoost)
    print("  -> Training TextInitRelationLightGCN strictly on train split (50 epochs)...")
    gnn_tr, gnn_va, gnn_te, gnn_sec = train_and_score_gnn(graph_data, train_df, val_df, test_df, epochs=50)
    gnn_only_test = compute_ranking_metrics(test_df, gnn_te)
    print(f"     (GNN standalone: nDCG@5={gnn_only_test['ndcg@5']:.4f}, trained in {gnn_sec}s)")

    # Strategy A: Validation-tuned score blend alpha * z(xgb) + (1 - alpha) * z(gnn)
    xm, xs = float(np.mean(xgb_scores_val)), float(np.std(xgb_scores_val))
    gm, gs = float(np.mean(gnn_va)), float(np.std(gnn_va))
    x_va_z, g_va_z = zscore(xgb_scores_val, xm, xs), zscore(gnn_va, gm, gs)
    x_te_z, g_te_z = zscore(xgb_scores_test, xm, xs), zscore(gnn_te, gm, gs)

    best_alpha, best_val_ndcg5 = 1.0, -1.0
    for alpha in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        blend_va = alpha * x_va_z + (1.0 - alpha) * g_va_z
        m_va = compute_ranking_metrics(val_df, blend_va)
        if m_va["ndcg@5"] > best_val_ndcg5:
            best_val_ndcg5 = m_va["ndcg@5"]
            best_alpha = alpha

    blend_te = best_alpha * x_te_z + (1.0 - best_alpha) * g_te_z
    blend_metrics_te = compute_ranking_metrics(test_df, blend_te)

    # Strategy B: 24-feature XGBoost + gnn_score
    tr_24 = train_df.copy()
    va_24 = val_df.copy()
    te_24 = test_df.copy()
    tr_24["gnn_score"] = gnn_tr
    va_24["gnn_score"] = gnn_va
    te_24["gnn_score"] = gnn_te
    xgb_gnn_model = train_xgb_ranker(tr_24, va_24, FEATURE_COLS + ["gnn_score"])
    feat_va_m = compute_ranking_metrics(va_24, xgb_gnn_model.predict(va_24[FEATURE_COLS + ["gnn_score"]]))
    feat_te_m = compute_ranking_metrics(te_24, xgb_gnn_model.predict(te_24[FEATURE_COLS + ["gnn_score"]]))

    # Pick winning fusion strictly on Validation nDCG@5
    if best_val_ndcg5 >= feat_va_m["ndcg@5"]:
        chosen_mode = f"score_blend(alpha={best_alpha})"
        stage5_metrics = blend_metrics_te
    else:
        chosen_mode = "feature_concat_24f"
        stage5_metrics = feat_te_m

    stage5_metrics["fusion_mode"] = chosen_mode
    stage5_metrics["gnn_train_sec"] = gnn_sec
    stage5_metrics["gnn_standalone_ndcg@5"] = gnn_only_test["ndcg@5"]
    results["5_plus_gnn"] = stage5_metrics
    print(f"  [5] + GNN [{chosen_mode}]: nDCG@5={stage5_metrics['ndcg@5']:.4f} | nDCG@10={stage5_metrics['ndcg@10']:.4f} | Recall@5={stage5_metrics['recall@5']:.4f} | Recall@10={stage5_metrics['recall@10']:.4f}")

    return {
        "split_name": split_name,
        "test_rows": int(len(test_df)),
        "test_sessions": int(test_df["session_id"].nunique()),
        "stages": results,
        "gnn_fusion_comparison": {
            "score_blend": {"alpha": best_alpha, "val_ndcg@5": best_val_ndcg5, "test": blend_metrics_te},
            "feature_concat_24f": {"val_ndcg@5": feat_va_m["ndcg@5"], "test": feat_te_m},
            "gnn_standalone_test": gnn_only_test,
        },
    }


def main():
    t0 = time.time()
    print("Loading aligned dataset, BM25 corpus tokens, and graph artifact...")
    df = load_aligned_dataset()
    cand_tokens, job_tokens = load_bm25_tokens()
    graph_data = torch.load(GRAPH_DATA_PATH, map_location="cpu", weights_only=False)

    tr_g, va_g, te_g = make_group_split(df)
    tr_t, va_t, te_t = make_chronological_split(df)

    res_group = run_ablation_on_split(
        "Session-Grouped Split (70/15/15)", tr_g, va_g, te_g, cand_tokens, job_tokens, graph_data
    )
    res_chrono = run_ablation_on_split(
        "Chronological Split (70/15/15)", tr_t, va_t, te_t, cand_tokens, job_tokens, graph_data
    )

    output = {
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 2),
        "session_grouped": res_group,
        "chronological": res_chrono,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 5-stage ablation results to: {OUT_JSON} (total {output['runtime_sec']}s)")


if __name__ == "__main__":
    main()
