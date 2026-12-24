#!/usr/bin/env python3
"""Precompute BAAI/bge-m3 cosine similarities for v3 (30 rich IT CVs x 10 VietnamWorks IT jobs)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CV_PATH = ROOT / "data" / "raw" / "it_cvs_30.csv"
JOB_PATH = ROOT / "data" / "raw" / "vietnam_it_jobs_10.csv"
OUT_PATH = ROOT / "evaluation" / "iaa_vn" / "vn_bge_m3_sims_v3.json"


def parse_json_skills(val) -> str:
    if pd.isna(val) or not str(val).strip():
        return ""
    s = str(val).strip()
    try:
        items = json.loads(s)
        if isinstance(items, list):
            return ", ".join(str(x) for x in items if str(x).strip())
    except Exception:
        pass
    return s.replace(";", ",")


def format_cv_text(row) -> str:
    parts = []
    if pd.notna(row.get("role_category")):
        parts.append(f"Role: {row['role_category']}")
    if pd.notna(row.get("original_category")):
        parts.append(f"Title: {row['original_category']}")
    if pd.notna(row.get("seniority_level")):
        parts.append(f"Level: {row['seniority_level']}")
    if pd.notna(row.get("exp_years")):
        parts.append(f"Experience: {row['exp_years']} years")
    sk = parse_json_skills(row.get("skills_json") or row.get("skills"))
    if sk:
        parts.append(f"Skills: {sk}")
    if pd.notna(row.get("resume_text")):
        parts.append(f"Resume: {str(row['resume_text']).strip()[:800]}")
    return "\n".join(parts)


def format_job_text(row) -> str:
    parts = []
    if pd.notna(row.get("title")):
        parts.append(f"Title: {row['title']}")
    if pd.notna(row.get("role_category")):
        parts.append(f"Role: {row['role_category']}")
    if pd.notna(row.get("company")):
        parts.append(f"Company: {row['company']}")
    if pd.notna(row.get("level")):
        parts.append(f"Level: {row['level']}")
    if pd.notna(row.get("experience")):
        parts.append(f"Experience: {row['experience']} years")
    if pd.notna(row.get("location")):
        parts.append(f"Location: {row['location']}")
    sk = parse_json_skills(row.get("skills"))
    if sk:
        parts.append(f"Skills: {sk}")
    if pd.notna(row.get("requirements")) and str(row["requirements"]).strip():
        parts.append(f"Requirements: {str(row['requirements']).strip()[:600]}")
    return "\n".join(parts)


def main():
    from sentence_transformers import SentenceTransformer

    cvs = pd.read_csv(CV_PATH, encoding="utf-8-sig")
    jobs = pd.read_csv(JOB_PATH, encoding="utf-8-sig")
    cv_texts = [format_cv_text(r) for _, r in cvs.iterrows()]
    job_texts = [format_job_text(r) for _, r in jobs.iterrows()]

    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    cv_vecs = model.encode(cv_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    job_vecs = model.encode(job_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    sims = np.matmul(cv_vecs, job_vecs.T)

    out = {}
    for i, cv in cvs.iterrows():
        cid = str(cv["cv_id"]).strip()
        for j, job in jobs.iterrows():
            jid = str(job["id"]).strip()
            out[f"{cid}__JOB_{jid}"] = round(float(np.clip(sims[i, j], 0.0, 1.0)), 6)

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {len(out)} BGE-M3 cosine similarities to {OUT_PATH}")


if __name__ == "__main__":
    main()
