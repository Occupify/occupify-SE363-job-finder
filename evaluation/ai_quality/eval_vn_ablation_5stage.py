#!/usr/bin/env python3
"""Run the EXACT 5-stage Ablation pipeline from Slide 12 on the v3 Domain Transfer set (300 pairs).

Matches Slide 12 models 1-to-1:
  1. Phổ biến nhất (Train-only)      -> JTH role_deg from LightGCN checkpoint (zero VN label leakage)
  2. BM25 (IDF)                      -> BM25Okapi (k1=1.5, b=0.75) on job corpus (zero label leakage)
  3. bge-m3 (Zero-shot)              -> BAAI/bge-m3 cosine similarity (vn_bge_m3_sims_v3.json)
  4. + XGBoost (5 mức)               -> best_xgb_ranker_5level.json (24 features: 23 + bm25_score)
  5. + GNN (LightGCN + XGB)          -> Inductive TextInitRelationLightGCN (text_init_lightgcn_full.pt)
                                        fused with XGBoost 5-level using JTH Group alpha=0.4 (zero VN tuning)

Note: Clearly records label provenance (AI-sim v3, not human-verified).
"""

from __future__ import annotations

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
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml_training.data_preprocessing import FEATURE_COLS, JobFeaturePreprocessor, remove_accents

CV_PATH = ROOT / "data" / "raw" / "it_cvs_30.csv"
JOB_PATH = ROOT / "data" / "raw" / "vietnam_it_jobs_10.csv"
CSV_A = ROOT / "evaluation" / "iaa_vn" / "labels_Tri_ai_sim_v3.csv"
CSV_B = ROOT / "evaluation" / "iaa_vn" / "labels_Tien_ai_sim_v3.csv"
ADJ_PATH = ROOT / "evaluation" / "iaa_vn" / "adjudication_mismatches_v3.csv"
BGE_SIMS_PATH = ROOT / "evaluation" / "iaa_vn" / "vn_bge_m3_sims_v3.json"
GNN_CKPT_PATH = ROOT / "ml_training" / "graph" / "artifacts" / "text_init_lightgcn_full.pt"
XGB5_PATH = ROOT / "ml_training" / "models" / "best_xgb_ranker_5level.json"
OUT_JSON = ROOT / "evaluation" / "results" / "vn_300_pairs_ablation_5stage.json"
OUT_MD = ROOT / "evaluation" / "results" / "vn_300_pairs_ablation_5stage.md"

ROLE_MAP_TO_JTH = {
    "DevOps / Cloud Engineer": ["devops engineer", "cloud engineer"],
    "Backend Developer": ["backend developer"],
    "Fullstack Developer": ["full stack developer", "fullstack developer"],
    "Frontend Developer": ["frontend developer"],
    "Mobile Developer (Android)": ["mobile developer", "android developer"],
    "IT Business Analyst": ["business analyst"],
    "QA / Software Tester": ["qa engineer", "software tester", "test engineer", "qa"],
    "Data Engineer": ["data engineer"],
    "AI / ML Engineer": ["ai engineer", "machine learning engineer"],
    "Security / Cybersecurity Engineer": ["cybersecurity engineer", "security engineer", "cybersecurity specialist"],
}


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


def parse_skill_list(raw_json_or_str, extra_text: str = "") -> List[str]:
    skills, seen = [], set()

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
    s = float(np.std(arr))
    return (arr - float(np.mean(arr))) / s if s > 1e-8 else np.zeros_like(arr, dtype=np.float32)


def build_projector(state_dict: dict, prefix: str, in_dim: int, out_dim: int) -> nn.Sequential:
    proj = nn.Sequential(
        nn.Identity(),
        nn.Linear(in_dim, out_dim),
        nn.LayerNorm(out_dim),
    )
    proj[1].weight.data.copy_(state_dict[f"{prefix}.1.weight"])
    proj[1].bias.data.copy_(state_dict[f"{prefix}.1.bias"])
    proj[2].weight.data.copy_(state_dict[f"{prefix}.2.weight"])
    proj[2].bias.data.copy_(state_dict[f"{prefix}.2.bias"])
    proj.eval()
    return proj


def compute_inductive_lightgcn_scores(
    cv_dicts: Dict[str, dict],
    job_dicts: Dict[str, dict],
    pair_df: pd.DataFrame,
    ckpt: dict,
) -> tuple[np.ndarray, Dict[str, object]]:
    from sentence_transformers import SentenceTransformer

    skill_names = [s.lower().strip() for s in ckpt["skill_names"]]
    role_names = [r.lower().strip() for r in ckpt["role_names"]]
    s_idx = {s: i for i, s in enumerate(skill_names)}
    r_idx = {r: i for i, r in enumerate(role_names)}

    s_emb_lut = ckpt["skill_gnn_emb"].astype(np.float32)
    r_emb_lut = ckpt["role_gnn_emb"].astype(np.float32)
    s_idf = ckpt["skill_idf"].astype(np.float32)
    r_idf = ckpt["role_idf"].astype(np.float32)
    default_s_idf = float(np.median(s_idf))
    default_r_idf = float(np.median(r_idf))

    sd = ckpt["state_dict"]
    dim = int(ckpt["embed_dim"])
    text_dim = int(sd["skill_proj.1.weight"].shape[1])
    skill_proj = build_projector(sd, "skill_proj", text_dim, dim)
    role_proj = build_projector(sd, "role_proj", text_dim, dim)
    beta = float(torch.sigmoid(sd["attr_mix_logit"]).item())

    # Collect unseen skills & roles for inductive projection via BGE-M3
    all_skills = sorted({s.lower().strip() for d in list(cv_dicts.values()) + list(job_dicts.values()) for s in d["skills"]})
    unseen_skills = [s for s in all_skills if s not in s_idx]
    all_roles = sorted({r.lower().strip() for d in list(cv_dicts.values()) + list(job_dicts.values()) for r in [d.get("role") or d.get("role_category", "")] if r})
    unseen_roles = [r for r in all_roles if r not in r_idx]

    embedder = SentenceTransformer("BAAI/bge-m3", device="cpu")
    skill_vecs: Dict[str, np.ndarray] = {}
    role_vecs: Dict[str, np.ndarray] = {}

    for s in all_skills:
        if s in s_idx:
            v = s_emb_lut[s_idx[s]]
            skill_vecs[s] = v / max(np.linalg.norm(v), 1e-8)

    if unseen_skills:
        raw_bge = embedder.encode(unseen_skills, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        with torch.no_grad():
            z = F.normalize(skill_proj(torch.from_numpy(raw_bge.astype(np.float32))), dim=-1).numpy()
        for s, v in zip(unseen_skills, z):
            skill_vecs[s] = v

    for r in all_roles:
        if r in r_idx:
            v = r_emb_lut[r_idx[r]]
            role_vecs[r] = v / max(np.linalg.norm(v), 1e-8)

    if unseen_roles:
        raw_bge_r = embedder.encode(unseen_roles, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        with torch.no_grad():
            z = F.normalize(role_proj(torch.from_numpy(raw_bge_r.astype(np.float32))), dim=-1).numpy()
        for r, v in zip(unseen_roles, z):
            role_vecs[r] = v

    def pool_node(skills: List[str], role_name: str) -> np.ndarray:
        s_ws, s_vs = [], []
        for s in skills:
            k = s.lower().strip()
            if k in skill_vecs:
                s_vs.append(skill_vecs[k])
                s_ws.append(float(s_idf[s_idx[k]]) if k in s_idx else default_s_idf)
        s_pool = np.average(np.stack(s_vs), axis=0, weights=s_ws) if s_vs else np.zeros(dim, dtype=np.float32)

        rk = role_name.lower().strip()
        r_pool = role_vecs.get(rk, np.zeros(dim, dtype=np.float32))
        if s_vs and rk in role_vecs:
            comb = beta * s_pool + (1.0 - beta) * r_pool
        elif s_vs:
            comb = s_pool
        else:
            comb = r_pool
        return comb / max(np.linalg.norm(comb), 1e-8)

    u_embs = {cid: pool_node(d["skills"], d["role"]) for cid, d in cv_dicts.items()}
    j_embs = {jid: pool_node(d["skills"], d["role_category"]) for jid, d in job_dicts.items()}

    scores = np.array([float(np.dot(u_embs[row.cv_id], j_embs[row.job_id])) for row in pair_df.itertuples(index=False)], dtype=np.float32)
    stats = {
        "total_unique_skills": len(all_skills),
        "matched_jth_skills": len(all_skills) - len(unseen_skills),
        "inductive_unseen_skills": len(unseen_skills),
        "matched_jth_roles": len(all_roles) - len(unseen_roles),
        "inductive_unseen_roles": len(unseen_roles),
        "learned_beta_skill_mix": round(beta, 4),
    }
    return scores, stats


def main():
    cvs = pd.read_csv(CV_PATH, encoding="utf-8-sig")
    jobs = pd.read_csv(JOB_PATH, encoding="utf-8-sig")
    df_a = pd.read_csv(CSV_A, encoding="utf-8-sig")
    df_b = pd.read_csv(CSV_B, encoding="utf-8-sig")
    adj = pd.read_csv(ADJ_PATH, encoding="utf-8-sig")

    lbl = df_a[["ma_mau", "nhan"]].merge(df_b[["ma_mau", "nhan"]], on="ma_mau", suffixes=("_A", "_B"))
    lbl = lbl.merge(adj[["ma_mau", "nhan_cuoi"]], on="ma_mau", how="left")
    lbl["final_label"] = lbl["nhan_cuoi"].fillna(lbl["nhan_A"]).astype(int)
    lbl_map = dict(zip(lbl["ma_mau"], lbl["final_label"]))
    bge_sims = json.loads(BGE_SIMS_PATH.read_text(encoding="utf-8"))

    ckpt = torch.load(str(GNN_CKPT_PATH), map_location="cpu", weights_only=False)
    role_deg_map = {r.lower().strip(): float(d) for r, d in zip(ckpt["role_names"], ckpt["role_deg"])}

    prep = JobFeaturePreprocessor()
    cv_raw_map, job_raw_map, cv_dicts, job_dicts, job_pop = {}, {}, {}, {}, {}

    for _, cv in cvs.iterrows():
        cid = str(cv["cv_id"]).strip()
        sk_list = parse_skill_list(cv.get("skills_json") or cv.get("skills"), str(cv.get("resume_text") or ""))
        cv_raw_map[cid] = " ".join([
            str(cv.get("role_category") or ""),
            str(cv.get("original_category") or ""),
            " ".join(sk_list),
            str(cv.get("resume_text") or ""),
        ])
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
        rc = str(job.get("role_category") or "")
        extra_txt = " ".join([str(job.get("title") or ""), str(job.get("requirements") or "")])
        sk_list = parse_skill_list(job.get("skills"), extra_txt)
        job_raw_map[jid] = " ".join([rc, str(job.get("title") or ""), " ".join(sk_list), str(job.get("requirements") or "")])
        job_dicts[jid] = {
            "skills": sk_list,
            "role_category": rc,
            "job_level": infer_level(f"{job.get('title', '')} {job.get('level', '')}"),
            "experience": job.get("experience"),
            "min_salary": None,
            "max_salary": None,
            "salary_raw": job.get("salary"),
            "locations": str(job.get("location") or ""),
        }
        # Popularity from JTH role_deg (strictly Train-side, zero VN label leakage)
        candidates = ROLE_MAP_TO_JTH.get(rc, [rc.lower()])
        deg_val = max((role_deg_map.get(c, 0.0) for c in candidates), default=0.0)
        job_pop[jid] = deg_val

    rows = []
    for cid in cv_dicts:
        for jid in job_dicts:
            mid = f"{cid}__JOB_{jid}"
            sem = float(bge_sims[mid])
            c = dict(cv_dicts[cid])
            c["semantic_similarity"] = sem
            feats = prep.extract_feature_dict(c, job_dicts[jid])
            feats.update({
                "ma_mau": mid, "cv_id": cid, "job_id": jid,
                "final_label": lbl_map[mid],
                "popularity": job_pop[jid],
                "bge_m3_sim": sem,
            })
            rows.append(feats)

    df = pd.DataFrame(rows)
    df["bm25_score"] = compute_bm25(cv_raw_map, job_raw_map, df)

    feat_24 = FEATURE_COLS + ["bm25_score"]
    xgb5 = xgb.XGBRanker()
    xgb5.load_model(str(XGB5_PATH))
    xgb5_scores = xgb5.predict(df[feat_24])

    gnn_scores, gnn_stats = compute_inductive_lightgcn_scores(cv_dicts, job_dicts, df, ckpt)

    # Exact same fusion alpha as Slide 12 Ablation (Chronological split only)
    main_res = json.loads((ROOT / "evaluation" / "results" / "main_5level_1to20_results.json").read_text(encoding="utf-8"))
    alpha_xgb = float(main_res["chronological"]["stages"]["5_plus_gnn"]["fusion_alpha_xgb"])
    fused_main = alpha_xgb * zscore(xgb5_scores) + (1.0 - alpha_xgb) * zscore(gnn_scores)

    stage_scores = {
        "1_most_popular": df["popularity"].to_numpy(),
        "2_bm25": df["bm25_score"].to_numpy(),
        "3_bge_m3": df["bge_m3_sim"].to_numpy(),
        "4_plus_xgboost_5level": xgb5_scores,
        "5_plus_gnn_lightgcn_xgb": fused_main,
    }
    extra_scores = {
        "gnn_standalone_inductive": gnn_scores,
    }

    res = {
        "benchmark_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": "v3 (data/raw/it_cvs_30.csv x vietnam_it_jobs_10.csv)",
        "label_source": "AI-sim v3 (Guideline v1.0, not human-verified)",
        "xgb_split": "chronological",
        "fusion_alpha_xgb_from_slide12_chrono": alpha_xgb,
        "job_popularity_jth_role_deg": {jid: {"role": job_dicts[jid]["role_category"], "jth_role_deg": job_pop[jid]} for jid in job_dicts},
        "gnn_inductive_stats": gnn_stats,
        "stages_rel_ge_1": {k: eval_ranking(df, v, rel_threshold=1) for k, v in stage_scores.items()},
        "stages_rel_ge_2": {k: eval_ranking(df, v, rel_threshold=2) for k, v in stage_scores.items()},
        "extra_rel_ge_1": {k: eval_ranking(df, v, rel_threshold=1) for k, v in extra_scores.items()},
        "extra_rel_ge_2": {k: eval_ranking(df, v, rel_threshold=2) for k, v in extra_scores.items()},
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    names = {
        "1_most_popular": "1. Phổ biến nhất (Train-only)",
        "2_bm25": "2. BM25 (IDF)",
        "3_bge_m3": "3. bge-m3 (Zero-shot)",
        "4_plus_xgboost_5level": "4. + XGBoost (5 mức)",
        "5_plus_gnn_lightgcn_xgb": "5. + GNN (LightGCN + XGB)",
    }
    lines = [
        "# Domain Transfer v3 — Đúng 5 giai đoạn như Slide 12 Ablation",
        "",
        f"- Nguồn nhãn: **{res['label_source']}**",
        f"- GNN Inductive stats: `{gnn_stats}`",
        f"- Fusion weight từ Slide 12 (Chronological): `alpha_xgb = {alpha_xgb}`, `alpha_gnn = {1-alpha_xgb:.1f}` (không tune trên VN)",
        "",
        "## Bảng chính (`label >= 1`, 29/30 CV; `label >= 2` cho cột strict)",
        "",
        "| Mô hình (Pipeline) | R@5 (≥1) | R@10 (≥1) | nDCG@5 (≥1) | nDCG@10 (≥1) | MRR (≥1) | R@5 (≥2) | MRR (≥2) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in stage_scores:
        m1, m2 = res["stages_rel_ge_1"][k], res["stages_rel_ge_2"][k]
        lines.append(
            f"| {names[k]} | {m1['recall@5']:.4f} | {m1['recall@10']:.4f} | "
            f"{m1['ndcg@5']:.4f} | {m1['ndcg@10']:.4f} | {m1['mrr']:.4f} | "
            f"{m2['recall@5']:.4f} | {m2['mrr']:.4f} |"
        )
    lines += [
        "",
        "## Tham khảo thêm",
        "",
        "| Biến thể | R@5 (≥1) | nDCG@5 (≥1) | nDCG@10 (≥1) | MRR (≥1) | R@5 (≥2) | MRR (≥2) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in extra_scores:
        m1, m2 = res["extra_rel_ge_1"][k], res["extra_rel_ge_2"][k]
        lines.append(
            f"| {k} | {m1['recall@5']:.4f} | {m1['ndcg@5']:.4f} | {m1['ndcg@10']:.4f} | "
            f"{m1['mrr']:.4f} | {m2['recall@5']:.4f} | {m2['mrr']:.4f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
