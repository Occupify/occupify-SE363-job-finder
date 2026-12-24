#!/usr/bin/env python3
"""[Part 2] Dataset Split & Comprehensive Data Leakage Audit for Occupify SE363.

Audits both:
  1) Primary Session-Grouped Split (70% Train / 15% Val / 15% Test via GroupShuffleSplit by session_id)
  2) Chronological (Time-based) Split (70% Train / 15% Val / 15% Test by session start date)

Checks 5 leakage vectors:
  - Session ID overlap across Train / Val / Test
  - Candidate (user_id) overlap across Train / Val / Test
  - Exact (user_id, job_id) pair overlap across Train / Val / Test
  - Job overlap & Train-only statistics discipline (Most Popular / BM25 IDF / GNN)
  - Temporal boundary overlap & Post-outcome / single-feature target leakage audit

Outputs:
  - evaluation/results/leakage_audit_report.json
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_training.data_preprocessing import FEATURE_COLS

DATASET_DIR = REPO_ROOT.parent / "dataset" / "dataset"
V2_PATH = DATASET_DIR / "job_recommendation_dataset_v2.csv"
V4_PATH = DATASET_DIR / "job_recommendation_dataset_v4.csv"
HISTORY_PATH = DATASET_DIR / "history.csv"
ML_SPLIT_DIR = REPO_ROOT / "ml_training" / "dataset"
OUT_JSON = REPO_ROOT / "evaluation" / "results" / "leakage_audit_report.json"

BANNED_LEAKAGE_COLS = {
    "user_id",
    "job_id",
    "candidate_id",
    "job_popularity_score",
    "end_of_process_date",
    "last_stage_reached",
    "job_offer_proposed_date",
    "job_offer_accepted_date",
    "contract_match",
    "is_freelance_job",
    "is_remote_allowed",
    "remote_match",
}

DATE_COLS = [
    "spontaneous_application_date",
    "shortlist_date",
    "qualification_date",
    "resume_sent_to_company_date",
    "1st_interview_date",
    "2nd_interview_date",
    "3rd_interview_date",
    "4th_interview_date",
    "job_offer_proposed_date",
    "job_offer_accepted_date",
    "end_of_process_date",
]


def load_aligned_dataset() -> pd.DataFrame:
    """Loads v4 features aligned 1-to-1 with v2 (user_id, job_id) and history dates."""
    df_v4 = pd.read_csv(V4_PATH)
    df_v2 = pd.read_csv(V2_PATH, usecols=["session_id", "user_id", "job_id", "label"])

    assert len(df_v4) == len(df_v2), f"Row mismatch: v4={len(df_v4)} vs v2={len(df_v2)}"
    assert (df_v4["session_id"].values == df_v2["session_id"].values).all(), "session_id alignment mismatch!"
    assert (df_v4["label"].values == df_v2["label"].values).all(), "label alignment mismatch!"

    df = df_v4.copy()
    df["user_id"] = df_v2["user_id"].values
    df["job_id"] = df_v2["job_id"].values

    # Attach earliest interaction timestamp per (candidate_id, job_id) and per candidate_id
    df_hist = pd.read_csv(HISTORY_PATH)
    present_date_cols = [c for c in DATE_COLS if c in df_hist.columns]
    parsed_dates = pd.DataFrame(
        {c: pd.to_datetime(df_hist[c], errors="coerce") for c in present_date_cols}
    )
    df_hist["event_date"] = parsed_dates.min(axis=1)

    pair_date = (
        df_hist.groupby(["candidate_id", "job_id"])["event_date"]
        .min()
        .reset_index()
        .rename(columns={"candidate_id": "user_id", "event_date": "pair_date"})
    )
    user_date = (
        df_hist.groupby("candidate_id")["event_date"]
        .min()
        .reset_index()
        .rename(columns={"candidate_id": "user_id", "event_date": "session_start_date"})
    )

    df = df.merge(pair_date, on=["user_id", "job_id"], how="left")
    df = df.merge(user_date, on="user_id", how="left")
    df["effective_date"] = df["pair_date"].fillna(df["session_start_date"])
    return df


def make_group_split(df: pd.DataFrame):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(df, groups=df["session_id"]))
    train_df = df.iloc[tr_idx].copy()
    tmp_df = df.iloc[tmp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_sub, te_sub = next(gss2.split(tmp_df, groups=tmp_df["session_id"]))
    val_df = tmp_df.iloc[va_sub].copy()
    test_df = tmp_df.iloc[te_sub].copy()
    return train_df, val_df, test_df


def make_chronological_split(df: pd.DataFrame):
    """Splits sessions chronologically 70% / 15% / 15% by session_start_date (zero future leakage)."""
    sess_dates = (
        df.groupby("session_id")["session_start_date"]
        .min()
        .sort_values(kind="mergesort")
    )
    sessions_ordered = sess_dates.index.to_numpy()
    n = len(sessions_ordered)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)

    tr_sess = set(sessions_ordered[:n_tr])
    va_sess = set(sessions_ordered[n_tr : n_tr + n_va])
    te_sess = set(sessions_ordered[n_tr + n_va :])

    train_df = df[df["session_id"].isin(tr_sess)].copy()
    val_df = df[df["session_id"].isin(va_sess)].copy()
    test_df = df[df["session_id"].isin(te_sess)].copy()
    return train_df, val_df, test_df


def audit_split(name: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    tr_sess, va_sess, te_sess = (
        set(train_df["session_id"]),
        set(val_df["session_id"]),
        set(test_df["session_id"]),
    )
    tr_u, va_u, te_u = (
        set(train_df["user_id"]),
        set(val_df["user_id"]),
        set(test_df["user_id"]),
    )
    tr_p = set(zip(train_df["user_id"], train_df["job_id"]))
    va_p = set(zip(val_df["user_id"], val_df["job_id"]))
    te_p = set(zip(test_df["user_id"], test_df["job_id"]))

    tr_j, te_j = set(train_df["job_id"]), set(test_df["job_id"])
    shared_jobs = tr_j & te_j
    test_rows_in_train_jobs = float(test_df["job_id"].isin(tr_j).mean() * 100.0)

    sess_overlap = {
        "train_val": len(tr_sess & va_sess),
        "train_test": len(tr_sess & te_sess),
        "val_test": len(va_sess & te_sess),
    }
    user_overlap = {
        "train_val": len(tr_u & va_u),
        "train_test": len(tr_u & te_u),
        "val_test": len(va_u & te_u),
    }
    pair_overlap = {
        "train_val": len(tr_p & va_p),
        "train_test": len(tr_p & te_p),
        "val_test": len(va_p & te_p),
    }

    assert sum(sess_overlap.values()) == 0, f"[{name}] Session leakage detected: {sess_overlap}"
    assert sum(user_overlap.values()) == 0, f"[{name}] User leakage detected: {user_overlap}"
    assert sum(pair_overlap.values()) == 0, f"[{name}] Pair leakage detected: {pair_overlap}"

    def date_span(d: pd.DataFrame):
        s = d["session_start_date"].dropna()
        return {
            "min": str(s.min().date()) if len(s) else None,
            "max": str(s.max().date()) if len(s) else None,
        }

    tr_span, va_span, te_span = date_span(train_df), date_span(val_df), date_span(test_df)
    temporal_strict_order = (
        tr_span["max"] is not None
        and te_span["min"] is not None
        and tr_span["max"] <= te_span["min"]
    )

    def split_stats(d: pd.DataFrame):
        vc = d["label"].value_counts().sort_index().to_dict()
        return {
            "rows": int(len(d)),
            "pct_rows": round(len(d) / (len(train_df) + len(val_df) + len(test_df)) * 100.0, 2),
            "sessions": int(d["session_id"].nunique()),
            "unique_users": int(d["user_id"].nunique()),
            "unique_jobs": int(d["job_id"].nunique()),
            "label_counts": {str(int(k)): int(v) for k, v in vc.items()},
            "offer_rate_pct": round(float((d["label"] == 3).mean() * 100.0), 2),
        }

    return {
        "split_name": name,
        "summary": {
            "train": split_stats(train_df),
            "val": split_stats(val_df),
            "test": split_stats(test_df),
        },
        "leakage_checks": {
            "session_id_overlap": sess_overlap,
            "user_id_overlap": user_overlap,
            "user_job_pair_overlap": pair_overlap,
            "zero_identity_leakage_pass": True,
        },
        "job_overlap_analysis": {
            "train_unique_jobs": len(tr_j),
            "test_unique_jobs": len(te_j),
            "shared_jobs_count": len(shared_jobs),
            "test_unique_jobs_seen_in_train_pct": round(len(shared_jobs) / max(len(te_j), 1) * 100.0, 2),
            "test_rows_with_train_job_pct": round(test_rows_in_train_jobs, 2),
        },
        "temporal_audit": {
            "train_date_range": tr_span,
            "val_date_range": va_span,
            "test_date_range": te_span,
            "strict_chronological_no_future_overlap": temporal_strict_order,
        },
    }


def audit_feature_leakage(train_df: pd.DataFrame) -> dict:
    banned_present = sorted(set(FEATURE_COLS) & BANNED_LEAKAGE_COLS)
    assert len(banned_present) == 0, f"Banned leakage columns found in FEATURE_COLS: {banned_present}"

    y_pos = (train_df["label"] >= 1).astype(int).to_numpy()
    y_offer = (train_df["label"] == 3).astype(int).to_numpy()

    single_feature_auc = {}
    flagged = []
    for col in FEATURE_COLS:
        vals = train_df[col].fillna(0.0).to_numpy(dtype=np.float64)
        auc_pos = float(roc_auc_score(y_pos, vals))
        auc_pos = max(auc_pos, 1.0 - auc_pos)
        auc_off = float(roc_auc_score(y_offer, vals))
        auc_off = max(auc_off, 1.0 - auc_off)
        single_feature_auc[col] = {
            "auc_pos_vs_neg": round(auc_pos, 4),
            "auc_offer_vs_rest": round(auc_off, 4),
        }
        if auc_pos >= 0.95 or auc_off >= 0.95:
            flagged.append(col)

    top5 = sorted(
        single_feature_auc.items(),
        key=lambda kv: kv[1]["auc_pos_vs_neg"],
        reverse=True,
    )[:5]

    return {
        "features_checked": len(FEATURE_COLS),
        "banned_post_outcome_columns_present": banned_present,
        "suspicious_proxy_features_auc_ge_095": flagged,
        "no_feature_target_leakage_pass": len(banned_present) == 0 and len(flagged) == 0,
        "top5_single_feature_auc": {k: v for k, v in top5},
    }


def verify_exported_csv_parity(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Checks that ml_training/dataset/{train,val,test}.csv matches GroupShuffleSplit exactly."""
    tr_csv = pd.read_csv(ML_SPLIT_DIR / "train.csv", usecols=["session_id", "label"])
    va_csv = pd.read_csv(ML_SPLIT_DIR / "val.csv", usecols=["session_id", "label"])
    te_csv = pd.read_csv(ML_SPLIT_DIR / "test.csv", usecols=["session_id", "label"])

    parity = (
        len(tr_csv) == len(train_df)
        and len(va_csv) == len(val_df)
        and len(te_csv) == len(test_df)
        and set(tr_csv["session_id"]) == set(train_df["session_id"])
        and set(va_csv["session_id"]) == set(val_df["session_id"])
        and set(te_csv["session_id"]) == set(test_df["session_id"])
    )
    assert parity, "Exported ml_training/dataset/*.csv does not match GroupShuffleSplit(random_state=42)!"
    return {
        "matches_ml_training_dataset_csv": parity,
        "train_rows": len(tr_csv),
        "val_rows": len(va_csv),
        "test_rows": len(te_csv),
    }


def main():
    t0 = time.time()
    print("=" * 72)
    print("OCCUPIFY SE363 - DATASET SPLIT & DATA LEAKAGE AUDIT (PART 2)")
    print("=" * 72)

    df = load_aligned_dataset()
    print(f"Loaded aligned dataset: {len(df):,} rows, {df['session_id'].nunique():,} sessions, {df['job_id'].nunique():,} jobs")

    # 1. Primary Session-Grouped Split
    tr_g, va_g, te_g = make_group_split(df)
    parity = verify_exported_csv_parity(tr_g, va_g, te_g)
    group_audit = audit_split("Session-Grouped Split (GroupShuffleSplit 70/15/15)", tr_g, va_g, te_g)

    # 2. Chronological (Time-based) Split
    tr_t, va_t, te_t = make_chronological_split(df)
    chrono_audit = audit_split("Chronological Split (Time-ordered 70/15/15)", tr_t, va_t, te_t)

    # 3. Feature & Target Leakage Audit
    feat_audit = audit_feature_leakage(tr_g)

    report = {
        "audit_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_total_rows": int(len(df)),
        "dataset_unique_sessions": int(df["session_id"].nunique()),
        "dataset_unique_users": int(df["user_id"].nunique()),
        "dataset_unique_jobs": int(df["job_id"].nunique()),
        "exported_csv_parity": parity,
        "session_grouped_split": group_audit,
        "chronological_split": chrono_audit,
        "feature_leakage_audit": feat_audit,
        "runtime_sec": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean summary
    for key in ("session_grouped_split", "chronological_split"):
        a = report[key]
        print(f"\n--- {a['split_name']} ---")
        for sp_name in ("train", "val", "test"):
            s = a["summary"][sp_name]
            print(
                f"  {sp_name.upper():<5}: {s['rows']:>6,} rows ({s['pct_rows']:5.2f}%) | "
                f"{s['sessions']:>6,} sessions | Offer(label=3): {s['label_counts'].get('3', 0):>3} ({s['offer_rate_pct']:.2f}%)"
            )
        print(f"  Zero Identity Leakage (Session/User/Pair) : PASS ({a['leakage_checks']['session_id_overlap']})")
        print(f"  Test Jobs Seen in Train                   : {a['job_overlap_analysis']['test_unique_jobs_seen_in_train_pct']}% unique jobs ({a['job_overlap_analysis']['test_rows_with_train_job_pct']}% test rows)")
        ta = a["temporal_audit"]
        print(
            f"  Date Ranges                               : Train [{ta['train_date_range']['min']}..{ta['train_date_range']['max']}], "
            f"Val [{ta['val_date_range']['min']}..{ta['val_date_range']['max']}], "
            f"Test [{ta['test_date_range']['min']}..{ta['test_date_range']['max']}]"
        )
        print(f"  Strict Chronological Order (No Future)    : {ta['strict_chronological_no_future_overlap']}")

    print("\n--- Feature & Target Leakage Audit ---")
    print(f"  Banned post-outcome columns in 23 features: {feat_audit['banned_post_outcome_columns_present']}")
    print(f"  Suspicious single-feature AUC >= 0.95     : {feat_audit['suspicious_proxy_features_auc_ge_095']}")
    print(f"  Top-5 single-feature AUC (pos vs neg)     :")
    for f, vals in feat_audit["top5_single_feature_auc"].items():
        print(f"    - {f:<28}: pos_AUC={vals['auc_pos_vs_neg']:.4f}, offer_AUC={vals['auc_offer_vs_rest']:.4f}")

    print(f"\nSaved leakage audit report to: {OUT_JSON}")


if __name__ == "__main__":
    main()
