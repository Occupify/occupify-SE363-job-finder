#!/usr/bin/env python3
"""Evaluate retrieval & ranking models on v3 (30 rich IT CVs x 10 VietnamWorks IT jobs = 300 pairs).

Reports Recall@1/3/5/10, nDCG@1/3/5/10 (graded ordinal relevance 0-3), and MRR for:
  0. Random reference (100 permutations average)
  1. BM25 (IDF fit strictly on the 10 jobs, zero label leakage)
  2. BGE-M3 (zero-shot multilingual cosine similarity)
  3. + XGBoost 4-level (23 features, JTH-trained)
  4. + XGBoost 5-level (24 features: 23 + bm25_score, JTH-trained)
  5. + XGBoost 5-level Offer-tuned (24 features, JTH-trained)
  6. Hybrid: 0.5 * z(BGE-M3) + 0.5 * z(XGBoost 5-level)
  7. Hybrid: 0.5 * z(BM25) + 0.5 * z(BGE-M3)
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml_training.data_preprocessing import FEATURE_COLS, JobFeaturePreprocessor, remove_accents


def _load_skill_aliases() -> Dict[str, str]:
    src = (ROOT / "services" / "cv_parser.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "_SKILL_ALIASES":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == "_SKILL_ALIASES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("Could not locate _SKILL_ALIASES in services/cv_parser.py")


_SKILL_ALIASES = _load_skill_aliases()
_SKILL_PAT = "|".join(re.escape(k) for k in sorted(_SKILL_ALIASES.keys(), key=len, reverse=True))
_SKILL_REGEX = re.compile(rf"(?<![a-zA-Z0-9+#])({_SKILL_PAT})(?![a-zA-Z0-9+#])", re.IGNORECASE)

CV_PATH = ROOT / "data" / "raw" / "it_cvs_30.csv"
JOB_PATH = ROOT / "data" / "raw" / "vietnam_it_jobs_10.csv"
DEFAULT_A = ROOT / "evaluation" / "iaa_vn" / "labels_Tri_ai_sim_v3.csv"
DEFAULT_B = ROOT / "evaluation" / "iaa_vn" / "labels_Tien_ai_sim_v3.csv"
DEFAULT_ADJ = ROOT / "evaluation" / "iaa_vn" / "adjudication_mismatches_v3.csv"
DEFAULT_SIMS = ROOT / "evaluation" / "iaa_vn" / "vn_bge_m3_sims_v3.json"
OUT_JSON = ROOT / "evaluation" / "results" / "vn_300_pairs_benchmark.json"
OUT_MD = ROOT / "evaluation" / "results" / "vn_300_pairs_benchmark.md"


def parse_skill_list(raw_json_or_str, extra_text: str = "") -> List[str]:
    skills = []
    seen = set()

    def add(s: str):
        s_clean = s.strip()
        if not s_clean:
            return
        canon = _SKILL_ALIASES.get(s_clean.lower(), s_clean)
        key = canon.lower()
        if key not in seen:
            seen.add(key)
            skills.append(canon)

    if pd.notna(raw_json_or_str) and str(raw_json_or_str).strip():
        txt = str(raw_json_or_str).strip()
        parsed = None
        if txt.startswith("["):
            try:
                parsed = json.loads(txt)
            except Exception:
                parsed = None
        if isinstance(parsed, list):
            for item in parsed:
                add(str(item))
        else:
            for item in re.split(r"[;,|\n]+", txt):
                add(item)

    if extra_text:
        for m in _SKILL_REGEX.finditer(extra_text):
            add(_SKILL_ALIASES[m.group(1).lower()])
    return skills


def tokenize(text: str) -> List[str]:
    norm = remove_accents(str(text or ""))
    return [t for t in re.findall(r"[a-z0-9+#\.]+", norm) if len(t) >= 2]


def infer_level(text: str) -> str:
    s = remove_accents(str(text or ""))
    for kw, lvl in [
        ("intern", "intern"), ("thuc tap", "intern"),
        ("fresher", "fresher"), ("moi tot nghiep", "entry"), ("entry", "entry"),
        ("junior", "junior"), ("senior", "senior"), ("lead", "lead"),
        ("mid", "middle"), ("middle", "middle"), ("nhan vien", "middle"),
    ]:
        if kw in s:
            return lvl
    return "middle"


def compute_bm25(cv_texts: Dict[str, str], job_texts: Dict[str, str], pair_df: pd.DataFrame, k1=1.5, b=0.75) -> np.ndarray:
    job_toks = {jid: tokenize(txt) for jid, txt in job_texts.items()}
    n_docs = len(job_toks)
    df_counts = Counter()
    total_len = 0
    for toks in job_toks.values():
        total_len += len(toks)
        for t in set(toks):
            df_counts[t] += 1
    avgdl = max(total_len / max(n_docs, 1), 1.0)
    idf = {t: math.log((n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in df_counts.items()}
    job_tf = {jid: Counter(toks) for jid, toks in job_toks.items()}
    job_dl = {jid: len(toks) for jid, toks in job_toks.items()}
    cv_toks = {cid: tokenize(txt) for cid, txt in cv_texts.items()}

    scores = np.zeros(len(pair_df), dtype=np.float32)
    for i, row in enumerate(pair_df.itertuples(index=False)):
        q = set(cv_toks[row.cv_id])
        tf_map = job_tf[row.job_id]
        dl = job_dl[row.job_id]
        norm = k1 * (1.0 - b + b * (dl / avgdl))
        s = 0.0
        for qt in q:
            tf = tf_map.get(qt, 0)
            if tf > 0:
                s += idf.get(qt, 0.0) * (tf * (k1 + 1.0)) / (tf + norm)
        scores[i] = s
    return scores


def eval_ranking(df: pd.DataFrame, scores: np.ndarray, rel_threshold: int = 1, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    work = pd.DataFrame({
        "cv_id": df["cv_id"].values,
        "label": df["final_label"].values.astype(float),
        "score": scores.astype(float) + rng.uniform(0.0, 1e-9, size=len(scores)),
    })
    ks = [1, 3, 5, 10]
    ndcgs = {k: [] for k in ks}
    recalls = {k: [] for k in ks}
    mrrs = []

    for _, g in work.groupby("cv_id"):
        g_sorted = g.sort_values("score", ascending=False)
        rels = g_sorted["label"].to_numpy()
        ideal = np.sort(rels)[::-1]
        bin_rels = (rels >= rel_threshold).astype(int)
        n_pos = int(bin_rels.sum())

        for k in ks:
            r_k = rels[:k]
            id_k = ideal[:k]
            disc = 1.0 / np.log2(np.arange(2, len(r_k) + 2))
            dcg = float(np.sum((2.0 ** r_k - 1.0) * disc))
            idcg = float(np.sum((2.0 ** id_k - 1.0) * disc))
            if idcg > 0:
                ndcgs[k].append(dcg / idcg)
            if n_pos > 0:
                recalls[k].append(float(bin_rels[:k].sum()) / n_pos)

        if n_pos > 0:
            hits = np.where(bin_rels == 1)[0]
            mrrs.append(1.0 / (hits[0] + 1))

    out = {"evaluated_sessions_ndcg": len(ndcgs[5]), "evaluated_sessions_rel": len(mrrs)}
    for k in ks:
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0, 4)
        out[f"recall@{k}"] = round(float(np.mean(recalls[k])) if recalls[k] else 0.0, 4)
    out["mrr"] = round(float(np.mean(mrrs)) if mrrs else 0.0, 4)
    return out


def zscore(arr: np.ndarray) -> np.ndarray:
    s = np.std(arr)
    return (arr - np.mean(arr)) / s if s > 1e-8 else np.zeros_like(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-a", type=Path, default=DEFAULT_A)
    parser.add_argument("--csv-b", type=Path, default=DEFAULT_B)
    parser.add_argument("--adjudication", type=Path, default=DEFAULT_ADJ)
    parser.add_argument("--sims", type=Path, default=DEFAULT_SIMS)
    parser.add_argument("--label-source", default="AI-sim v3 (v1.0 guideline, not human-verified)")
    args = parser.parse_args()

    cvs = pd.read_csv(CV_PATH, encoding="utf-8-sig")
    jobs = pd.read_csv(JOB_PATH, encoding="utf-8-sig")
    df_a = pd.read_csv(args.csv_a, encoding="utf-8-sig")
    df_b = pd.read_csv(args.csv_b, encoding="utf-8-sig")
    adj = pd.read_csv(args.adjudication, encoding="utf-8-sig")

    lbl = df_a[["ma_mau", "nhan"]].merge(df_b[["ma_mau", "nhan"]], on="ma_mau", suffixes=("_A", "_B"))
    lbl = lbl.merge(adj[["ma_mau", "nhan_cuoi"]], on="ma_mau", how="left")
    lbl["final_label"] = lbl["nhan_cuoi"].fillna(lbl["nhan_A"]).astype(int)
    lbl_map = dict(zip(lbl["ma_mau"], lbl["final_label"]))

    bge_sims = json.loads(args.sims.read_text(encoding="utf-8")) if args.sims.exists() else {}

    prep = JobFeaturePreprocessor()
    cv_raw_map, job_raw_map, cv_dicts, job_dicts = {}, {}, {}, {}

    for _, cv in cvs.iterrows():
        cid = str(cv["cv_id"]).strip()
        sk_list = parse_skill_list(cv.get("skills_json") or cv.get("skills"), str(cv.get("resume_text") or ""))
        full_txt = " ".join([
            str(cv.get("role_category") or ""),
            str(cv.get("original_category") or ""),
            " ".join(sk_list),
            str(cv.get("resume_text") or ""),
        ])
        cv_raw_map[cid] = full_txt
        cv_dicts[cid] = {
            "skills": sk_list,
            "role": str(cv.get("role_category") or ""),
            "level": infer_level(cv.get("seniority_level")),
            "experience_years": prep.parse_experience_years(cv.get("exp_years"), 1.0),
            "expected_salary": 25_000_000.0,
            "location": "",
        }

    for _, job in jobs.iterrows():
        jid = str(job["id"]).strip()
        extra_txt = " ".join([str(job.get("title") or ""), str(job.get("requirements") or "")])
        sk_list = parse_skill_list(job.get("skills"), extra_txt)
        full_txt = " ".join([
            str(job.get("role_category") or ""),
            str(job.get("title") or ""),
            " ".join(sk_list),
            str(job.get("requirements") or ""),
        ])
        job_raw_map[jid] = full_txt
        job_dicts[jid] = {
            "skills": sk_list,
            "role_category": str(job.get("role_category") or ""),
            "job_level": infer_level(f"{job.get('title', '')} {job.get('level', '')}"),
            "experience": job.get("experience"),
            "min_salary": None,
            "max_salary": None,
            "salary_raw": job.get("salary"),
            "locations": str(job.get("location") or ""),
        }

    rows = []
    for cid in cv_dicts:
        for jid in job_dicts:
            mid = f"{cid}__JOB_{jid}"
            sem = float(bge_sims.get(mid, 0.5))
            c = dict(cv_dicts[cid])
            c["semantic_similarity"] = sem
            feats = prep.extract_feature_dict(c, job_dicts[jid])
            feats.update({"ma_mau": mid, "cv_id": cid, "job_id": jid, "final_label": lbl_map[mid], "bge_m3_sim": sem})
            rows.append(feats)

    df = pd.DataFrame(rows)
    df["bm25_score"] = compute_bm25(cv_raw_map, job_raw_map, df)

    feat_stats = {}
    for col in ["semantic_similarity", "skill_overlap_count", "skill_coverage_ratio", "jaccard_skill_similarity",
                "user_skills_count", "job_required_skills_count", "is_category_match", "level_gap", "bm25_score"]:
        feat_stats[col] = {
            "mean": round(float(df[col].mean()), 4),
            "zero_pct": round(float((df[col] == 0).mean() * 100), 1),
            "spearman_corr": round(float(df[col].corr(df["final_label"], method="spearman")), 4),
        }

    feat_23 = FEATURE_COLS
    feat_24 = FEATURE_COLS + ["bm25_score"]

    score_dict = {
        "1_bm25": df["bm25_score"].to_numpy(),
        "2_bge_m3_zero_shot": df["bge_m3_sim"].to_numpy(),
    }

    m4 = xgb.XGBRanker()
    m4.load_model(str(ROOT / "ml_training" / "models" / "best_xgb_ranker.json"))
    score_dict["3_xgb_4level_23feat"] = m4.predict(df[feat_23])

    m5 = xgb.XGBRanker()
    m5.load_model(str(ROOT / "ml_training" / "models" / "best_xgb_ranker_5level.json"))
    score_dict["4_xgb_5level_24feat"] = m5.predict(df[feat_24])

    m5t = xgb.XGBRanker()
    m5t.load_model(str(ROOT / "ml_training" / "models" / "best_xgb_ranker_5level_offer_tuned.json"))
    score_dict["5_xgb_5level_offer_tuned"] = m5t.predict(df[feat_24])

    score_dict["6_hybrid_bge_plus_xgb5"] = 0.5 * zscore(score_dict["2_bge_m3_zero_shot"]) + 0.5 * zscore(score_dict["4_xgb_5level_24feat"])
    score_dict["7_hybrid_bm25_plus_bge"] = 0.5 * zscore(score_dict["1_bm25"]) + 0.5 * zscore(score_dict["2_bge_m3_zero_shot"])

    rand_rel1, rand_rel2 = [], []
    rng = np.random.default_rng(42)
    for s in range(100):
        rs = rng.random(len(df))
        rand_rel1.append(eval_ranking(df, rs, rel_threshold=1, seed=s))
        rand_rel2.append(eval_ranking(df, rs, rel_threshold=2, seed=s))

    def avg_metrics(lst):
        keys = [k for k in lst[0] if k.startswith(("ndcg", "recall", "mrr"))]
        out = {k: round(float(np.mean([x[k] for x in lst])), 4) for k in keys}
        out["evaluated_sessions_ndcg"] = lst[0]["evaluated_sessions_ndcg"]
        out["evaluated_sessions_rel"] = lst[0]["evaluated_sessions_rel"]
        return out

    results = {
        "benchmark_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": "v3 (data/raw/it_cvs_30.csv x vietnam_it_jobs_10.csv)",
        "label_source": args.label_source,
        "dataset": {"cvs": int(df["cv_id"].nunique()), "jobs": int(df["job_id"].nunique()), "pairs": int(len(df))},
        "label_distribution": {str(int(k)): int(v) for k, v in df["final_label"].value_counts().sort_index().items()},
        "bge_m3_sims_loaded": len(bge_sims),
        "feature_diagnostics": feat_stats,
        "gnn_note": "LightGCN (JTH-trained) cannot directly score brand-new unseen CV/Job nodes without retraining on interaction edges (cold-start limitation).",
        "metrics_rel_ge_1": {"0_random_100avg": avg_metrics(rand_rel1)},
        "metrics_rel_ge_2": {"0_random_100avg": avg_metrics(rand_rel2)},
    }
    for name, sc in score_dict.items():
        results["metrics_rel_ge_1"][name] = eval_ranking(df, sc, rel_threshold=1)
        results["metrics_rel_ge_2"][name] = eval_ranking(df, sc, rel_threshold=2)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    n_ge1 = results["metrics_rel_ge_1"]["1_bm25"]["evaluated_sessions_rel"]
    n_ge2 = results["metrics_rel_ge_2"]["1_bm25"]["evaluated_sessions_rel"]
    lines = [
        "# Benchmark Domain Transfer v3 (30 IT CVs giàu skill × 10 Job VietnamWorks = 300 cặp)",
        "",
        f"- Nguồn nhãn: **{args.label_source}**",
        f"- Phân bố nhãn cuối: `{results['label_distribution']}`",
        f"- Số cặp có điểm `bge-m3`: **{len(bge_sims)}** / 300",
        "",
        f"## Bảng 1: Ngưỡng liên quan `label >= 1` ({n_ge1}/30 CV có ≥1 tin phù hợp)",
        "",
        "| Mô hình | R@1 | R@3 | R@5 | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results["metrics_rel_ge_1"].items():
        lines.append(f"| {name} | {m['recall@1']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | {m['ndcg@1']:.4f} | {m['ndcg@3']:.4f} | {m['ndcg@5']:.4f} | {m['ndcg@10']:.4f} | {m['mrr']:.4f} |")

    lines += [
        "",
        f"## Bảng 2: Ngưỡng liên quan chặt `label >= 2` ({n_ge2}/30 CV có ≥1 tin khá/rất phù hợp)",
        "",
        "| Mô hình | R@1 | R@3 | R@5 | nDCG@5 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results["metrics_rel_ge_2"].items():
        lines.append(f"| {name} | {m['recall@1']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | {m['ndcg@5']:.4f} | {m['mrr']:.4f} |")

    lines += [
        "",
        "## Thống kê đặc trưng trên bộ v3",
        "",
        "| Đặc trưng | Mean | Tỷ lệ = 0 (%) | Spearman vs nhãn |",
        "| --- | ---: | ---: | ---: |",
    ]
    for col, st in feat_stats.items():
        lines.append(f"| `{col}` | {st['mean']:.4f} | {st['zero_pct']:.1f}% | {st['spearman_corr']:+.4f} |")

    lines += ["", f"> Ghi chú: {results['gnn_note']}", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
