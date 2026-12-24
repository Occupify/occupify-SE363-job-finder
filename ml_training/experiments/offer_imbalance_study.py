#!/usr/bin/env python3
"""[Part 3] Offer Class-Imbalance Study (Before vs After) for Occupify SE363.

In train.csv, label distribution is severely imbalanced:
  - 0 (Negative / Application): 30,566 (53.26%)
  - 1 (Qualification/Shortlist): 21,840 (38.05%)
  - 2 (Interview):               4,021 ( 7.01%)
  - 3 (Offer):                     965 ( 1.68%)

Compares BEFORE (Baseline XGBRanker) against 4 imbalance mitigation strategies:
  1. Baseline (Before): XGBRanker(rank:ndcg) on raw labels {0,1,2,3}, uniform weights
  2. Query-Group Weighted LambdaMART: sample_weight per session group boosting Offer sessions
  3. Exponential Relevance Gain Mapping: {0:0, 1:1, 2:3, 3:7} amplifying Offer |delta NDCG|
  4. Merge Interview + Offer (label >= 2 -> 2): reduces variance from rare 1.68% Offer class
  5. Combined (Query-Group Weight + Gain Mapping): tuned on Val Offer metrics

Evaluates on BOTH:
  - Overall ranking metrics (nDCG@5, nDCG@10, Recall@5, Recall@10, MRR; rel >= 1)
  - Offer-specific ranking metrics (sessions containing label == 3:
    Offer Recall@1/3/5/10, Offer MRR, Offer nDCG@5, Offer AP)
  - High-Intent ranking metrics (sessions containing label >= 2:
    High-Intent Recall@1/3/5, High-Intent MRR, High-Intent nDCG@5)

Outputs:
  - evaluation/results/offer_imbalance_before_after.json
  - ml_training/models/best_xgb_ranker_offer_tuned.json
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_training.data_preprocessing import FEATURE_COLS

DATA_DIR = REPO_ROOT / "ml_training" / "dataset"
MODEL_DIR = REPO_ROOT / "ml_training" / "models"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "offer_imbalance_before_after.json"
DISCOUNTS = 1.0 / np.log2(np.arange(2, 64))


def evaluate_comprehensive(df_eval: pd.DataFrame, preds: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Evaluates Overall (rel>=1), High-Intent (rel>=2), and Offer-only (label==3) ranking metrics."""
    work = pd.DataFrame(
        {
            "session_id": df_eval["session_id"].values,
            "label": df_eval["label"].values,
            "pred": preds.astype(np.float64),
        }
    )

    overall_rows = []
    high_intent_rows = []
    offer_rows = []

    for _, grp in work.groupby("session_id", sort=False):
        labels = grp["label"].to_numpy()
        if len(labels) < 2 or labels.max() == 0:
            continue

        order = np.argsort(-grp["pred"].to_numpy())
        sorted_l = labels[order]
        ideal_l = np.sort(labels)[::-1]

        # 1. Overall (rel >= 1, standard graded nDCG on original {0,1,2,3})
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
        first_r = int(np.argmax(is_rel))
        m_all["mrr"] = 1.0 / (first_r + 1)
        overall_rows.append(m_all)

        # 2. High-Intent (Interview + Offer: label >= 2)
        if (labels >= 2).any():
            is_hi = (sorted_l >= 2).astype(np.int32)
            tot_hi = int(is_hi.sum())
            cum_hi = np.cumsum(is_hi)
            ideal_hi = np.sort(is_hi)[::-1]
            m_hi = {}
            for k in (1, 3, 5):
                sk, ik = is_hi[:k], ideal_hi[:k]
                dcg = float(np.sum(sk * DISCOUNTS[: len(sk)]))
                idcg = float(np.sum(ik * DISCOUNTS[: len(ik)]))
                m_hi[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0
                h = int(cum_hi[min(k, len(cum_hi)) - 1])
                m_hi[f"recall@{k}"] = h / tot_hi
            first_hi = int(np.argmax(is_hi))
            m_hi["mrr"] = 1.0 / (first_hi + 1)
            high_intent_rows.append(m_hi)

        # 3. Offer-only (label == 3)
        if (labels == 3).any():
            is_off = (sorted_l == 3).astype(np.int32)
            tot_off = int(is_off.sum())
            cum_off = np.cumsum(is_off)
            ideal_off = np.sort(is_off)[::-1]
            m_off = {}
            for k in (1, 3, 5, 10):
                sk, ik = is_off[:k], ideal_off[:k]
                dcg = float(np.sum(sk * DISCOUNTS[: len(sk)]))
                idcg = float(np.sum(ik * DISCOUNTS[: len(ik)]))
                m_off[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 1.0
                h = int(cum_off[min(k, len(cum_off)) - 1])
                m_off[f"recall@{k}"] = h / tot_off
            first_off = int(np.argmax(is_off))
            m_off["mrr"] = 1.0 / (first_off + 1)
            # Average Precision for Offer in this session
            prec_at_i = cum_off / np.arange(1, len(is_off) + 1)
            m_off["ap"] = float(np.sum(prec_at_i * is_off) / tot_off)
            offer_rows.append(m_off)

    return {
        "overall_sessions": len(overall_rows),
        "high_intent_sessions": len(high_intent_rows),
        "offer_sessions": len(offer_rows),
        "overall": {k: round(float(v), 4) for k, v in pd.DataFrame(overall_rows).mean().to_dict().items()},
        "high_intent_ge2": {k: round(float(v), 4) for k, v in pd.DataFrame(high_intent_rows).mean().to_dict().items()},
        "offer_only_eq3": {k: round(float(v), 4) for k, v in pd.DataFrame(offer_rows).mean().to_dict().items()},
    }


def compute_group_weights(df: pd.DataFrame, offer_weight: float = 1.0, interview_weight: float = 1.0) -> np.ndarray:
    """Computes 1 weight per query group (session_id) for XGBRanker sample_weight."""
    grp_max = df.groupby("session_id", sort=False)["label"].max().to_numpy()
    w = np.ones(len(grp_max), dtype=np.float32)
    w[grp_max == 2] = interview_weight
    w[grp_max == 3] = offer_weight
    return w


def train_variant(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_map: Optional[Dict[int, int]] = None,
    offer_weight: float = 1.0,
    interview_weight: float = 1.0,
    pair_method: str = "mean",
) -> xgb.XGBRanker:
    y_tr = train_df["label"].map(label_map).to_numpy() if label_map else train_df["label"].to_numpy()
    y_va = val_df["label"].map(label_map).to_numpy() if label_map else val_df["label"].to_numpy()

    grp_tr = train_df["session_id"].value_counts(sort=False).to_numpy()
    grp_va = val_df["session_id"].value_counts(sort=False).to_numpy()

    sample_w = None
    if offer_weight != 1.0 or interview_weight != 1.0:
        sample_w = compute_group_weights(train_df, offer_weight=offer_weight, interview_weight=interview_weight)

    params = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@5",
        "n_estimators": 300,
        "learning_rate": 0.04,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "early_stopping_rounds": 25,
    }
    if pair_method == "topk":
        params["lambdarank_pair_method"] = "topk"
        params["lambdarank_num_pair_per_sample"] = 5

    ranker = xgb.XGBRanker(**params)
    ranker.fit(
        train_df[FEATURE_COLS],
        y_tr,
        group=grp_tr,
        sample_weight=sample_w,
        eval_set=[(val_df[FEATURE_COLS], y_va)],
        eval_group=[grp_va],
        verbose=False,
    )
    return ranker


def main():
    t0 = time.time()
    print("=" * 74)
    print("OCCUPIFY SE363 - OFFER CLASS-IMBALANCE STUDY (BEFORE vs AFTER) [PART 3]")
    print("=" * 74)

    # Shuffle within sessions before grouping so positive rows are not biased to index 0
    train_df = pd.read_csv(DATA_DIR / "train.csv").sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)
    val_df = pd.read_csv(DATA_DIR / "val.csv").sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)
    test_df = pd.read_csv(DATA_DIR / "test.csv").sample(frac=1.0, random_state=42).sort_values("session_id", kind="mergesort").reset_index(drop=True)

    tr_dist = train_df["label"].value_counts().sort_index().to_dict()
    print("Train label distribution:", {int(k): int(v) for k, v in tr_dist.items()})

    experiments = [
        (
            "before_baseline",
            "Trước (Baseline XGBRanker)",
            dict(label_map=None, offer_weight=1.0, interview_weight=1.0, pair_method="mean"),
        ),
        (
            "after_group_weight_3x",
            "LambdaMART + Trọng số nhóm Offer (3x)",
            dict(label_map=None, offer_weight=3.0, interview_weight=1.5, pair_method="topk"),
        ),
        (
            "after_group_weight_5x",
            "LambdaMART + Trọng số nhóm Offer (5x)",
            dict(label_map=None, offer_weight=5.0, interview_weight=2.0, pair_method="topk"),
        ),
        (
            "after_gain_mapping",
            "LambdaMART + Gain Mapping {0,1,3,7}",
            dict(label_map={0: 0, 1: 1, 2: 3, 3: 7}, offer_weight=1.0, interview_weight=1.0, pair_method="topk"),
        ),
        (
            "after_merge_interview_offer",
            "Gộp Interview + Offer (label>=2 -> 2)",
            dict(label_map={0: 0, 1: 1, 2: 2, 3: 2}, offer_weight=1.0, interview_weight=1.0, pair_method="topk"),
        ),
        (
            "after_combined_weight_gain",
            "Kết hợp Trọng số nhóm (3x) + Gain {0,1,3,7}",
            dict(label_map={0: 0, 1: 1, 2: 3, 3: 7}, offer_weight=3.0, interview_weight=1.5, pair_method="topk"),
        ),
    ]

    results = {}
    best_model = None
    best_key = None
    best_val_offer_score = -1.0

    for key, desc, cfg in experiments:
        model = train_variant(train_df, val_df, **cfg)
        val_metrics = evaluate_comprehensive(val_df, model.predict(val_df[FEATURE_COLS]))
        test_metrics = evaluate_comprehensive(test_df, model.predict(test_df[FEATURE_COLS]))

        results[key] = {
            "description": desc,
            "config": cfg,
            "best_iteration": int(getattr(model, "best_iteration", 0)),
            "val": val_metrics,
            "test": test_metrics,
        }

        ov = test_metrics["overall"]
        hi = test_metrics["high_intent_ge2"]
        of = test_metrics["offer_only_eq3"]
        print(
            f"\n[{desc}]\n"
            f"  Overall (rel>=1)   : nDCG@5={ov['ndcg@5']:.4f} | nDCG@10={ov['ndcg@10']:.4f} | Recall@5={ov['recall@5']:.4f} | MRR={ov['mrr']:.4f}\n"
            f"  High-Intent (>=2)  : nDCG@5={hi['ndcg@5']:.4f} | Recall@1={hi['recall@1']:.4f} | Recall@3={hi['recall@3']:.4f} | MRR={hi['mrr']:.4f}\n"
            f"  Offer Only (==3)   : nDCG@5={of['ndcg@5']:.4f} | Recall@1={of['recall@1']:.4f} | Recall@3={of['recall@3']:.4f} | MRR={of['mrr']:.4f} | AP={of['ap']:.4f}"
        )

        # Select best post-mitigation model strictly on Validation composite Offer + High-Intent + Overall score
        if key != "before_baseline":
            val_score = (
                0.5 * val_metrics["offer_only_eq3"]["ndcg@5"]
                + 0.3 * val_metrics["offer_only_eq3"]["mrr"]
                + 0.2 * val_metrics["overall"]["ndcg@5"]
            )
            if val_score > best_val_offer_score:
                best_val_offer_score = val_score
                best_model = model
                best_key = key

    # Save best offer-tuned model checkpoint
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tuned_model_path = MODEL_DIR / "best_xgb_ranker_offer_tuned.json"
    if best_model is not None:
        best_model.save_model(str(tuned_model_path))

    # Compute Before -> Best After delta summary
    base_test = results["before_baseline"]["test"]
    best_test = results[best_key]["test"]
    deltas = {
        "best_strategy_key": best_key,
        "best_strategy_description": results[best_key]["description"],
        "overall_ndcg@5_delta": round(best_test["overall"]["ndcg@5"] - base_test["overall"]["ndcg@5"], 4),
        "offer_ndcg@5_delta": round(best_test["offer_only_eq3"]["ndcg@5"] - base_test["offer_only_eq3"]["ndcg@5"], 4),
        "offer_recall@1_delta": round(best_test["offer_only_eq3"]["recall@1"] - base_test["offer_only_eq3"]["recall@1"], 4),
        "offer_recall@3_delta": round(best_test["offer_only_eq3"]["recall@3"] - base_test["offer_only_eq3"]["recall@3"], 4),
        "offer_mrr_delta": round(best_test["offer_only_eq3"]["mrr"] - base_test["offer_only_eq3"]["mrr"], 4),
        "high_intent_mrr_delta": round(best_test["high_intent_ge2"]["mrr"] - base_test["high_intent_ge2"]["mrr"], 4),
    }

    report = {
        "study_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 2),
        "train_label_distribution": {str(int(k)): int(v) for k, v in tr_dist.items()},
        "best_offer_tuned_model": str(tuned_model_path),
        "before_vs_best_after_delta": deltas,
        "experiments": results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'=' * 74}")
    print(f"Best Strategy (selected on Val): {results[best_key]['description']}")
    print(f"Deltas on Test: {json.dumps(deltas, ensure_ascii=False)}")
    print(f"Saved report to: {OUT_JSON}")
    print(f"Saved tuned model to: {tuned_model_path}")
    print("=" * 74)


if __name__ == "__main__":
    main()
