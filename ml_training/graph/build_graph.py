#!/usr/bin/env python3
"""[Step 1] Clean 4-Entity Recruitment Knowledge Graph Builder (JTH Dataset).

Builds a leak-free 4-entity graph (User, Job, Skill, Role) directly from
JTH raw tables (candidates.csv, jobs.csv, history.csv):
- Excludes Industry (eliminating 30%-49% super-nodes and VN serving schema mismatch)
- Excludes v1.csv ghost nodes (1,744 jobs with zero interactions)
- Includes llm_programming_languages in Skill extraction
- Assigns progressive hiring-funnel weights (Application Made=0.5 .. Offer=3.0)
- Computes IDF weights 1 / log(1 + deg) for Skill & Role nodes
- Encodes Skill & Role names with BAAI/bge-m3 (1024-d) for inductive GNN initialization
- Generates two strict leak-free benchmarks with 100-negative test pools:
    1) Temporal Cold-Start Split (70% train / 10% val / 20% test chronologically)
    2) Warm Leave-Last-Out Split (for users with >= 2 interactions)
"""

import argparse
import bisect
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_JTH_DIR = r"d:\Occupify\dataset\dataset"
DEFAULT_OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "artifacts", "graph_data.pt"
)

SKILL_COLS = [
    "skills",
    "llm_hard_skills",
    "llm_tools_technologies",
    "llm_programming_languages",
]
ROLE_COLS = ["job_category", "llm_job_category"]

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

FUNNEL_WEIGHT_MAP = {
    "Application Made": 0.5,
    "Qualification": 1.0,
    "Shortlist": 1.0,
    "Resume Sent": 2.0,
    "1st Interview": 2.0,
    "2nd Interview": 3.0,
    "3rd Interview": 3.0,
    "4th Interview": 3.0,
    "Offer Received": 3.0,
    "Offer Accepted": 3.0,
}


def parse_semicolon_tokens(row: pd.Series, cols: List[str]) -> Set[str]:
    tokens: Set[str] = set()
    for col in cols:
        val = row.get(col)
        if pd.notna(val) and isinstance(val, str):
            for part in val.split(";"):
                tok = part.strip().lower()
                if tok and not tok.startswith("_rare"):
                    tokens.add(tok)
    return tokens


def compute_bge_embeddings(
    skill_names: List[str],
    role_names: List[str],
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encodes Skill & Role names into L2-normalized dense vectors via SentenceTransformer."""
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  -> Loading text encoder '{model_name}' on {device}...")
    t0 = time.time()
    model = SentenceTransformer(model_name, device=device)

    skill_prompts = [f"Technical skill or software tool: {s}" for s in skill_names]
    role_prompts = [f"Job role or career position: {r}" for r in role_names]

    print(f"  -> Encoding {len(skill_prompts):,} skills and {len(role_prompts):,} roles...")
    skill_emb = model.encode(
        skill_prompts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    role_emb = model.encode(
        role_prompts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    print(
        f"  -> Encoded text features in {time.time() - t0:.1f}s: "
        f"skills={skill_emb.shape}, roles={role_emb.shape}"
    )
    return skill_emb, role_emb


def sample_eval_negatives(
    eval_pairs: List[Tuple[int, int, float, int]],
    user_all_pos: Dict[int, Set[int]],
    user_roles: List[List[int]],
    job_role_index: Dict[int, List[Tuple[int, int]]],
    all_jobs_by_date: Tuple[List[int], List[int]],
    num_neg: int = 100,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples 100 time-aware negatives per eval (user, pos_job) pair (50% same-role hard, 50% random).

    Returns:
        eval_u: (M,) int64 user indices
        eval_pos_j: (M,) int64 positive job indices
        eval_neg_j: (M, num_neg) int64 negative job indices
    """
    rng = random.Random(seed)
    sorted_dates, sorted_jids = all_jobs_by_date
    role_dates = {r: [d for d, _ in lst] for r, lst in job_role_index.items()}
    role_jids = {r: [j for _, j in lst] for r, lst in job_role_index.items()}
    all_j_set = sorted_jids

    eval_u, eval_pos_j, eval_neg_j = [], [], []
    half = num_neg // 2

    for u, pos_j, _w, d_ord in eval_pairs:
        forbidden = user_all_pos.get(u, set())
        w_min = d_ord - 180
        w_max = d_ord + 14

        sampled: List[int] = []
        sampled_set: Set[int] = set()

        # 50% hard negatives: jobs sharing a role with the user in the active time window
        hard_pool_set: Set[int] = set()
        for r in user_roles[u]:
            if r in role_dates:
                d_list = role_dates[r]
                j_list = role_jids[r]
                lo = bisect.bisect_left(d_list, w_min)
                hi = bisect.bisect_right(d_list, w_max)
                hard_pool_set.update(j_list[lo:hi])
        hard_pool = [j for j in hard_pool_set if j not in forbidden]
        if hard_pool:
            k_hard = min(len(hard_pool), half)
            chosen = rng.sample(hard_pool, k_hard)
            sampled.extend(chosen)
            sampled_set.update(chosen)

        # Remaining: random jobs in the active time window
        need = num_neg - len(sampled)
        if need > 0:
            lo = bisect.bisect_left(sorted_dates, w_min)
            hi = bisect.bisect_right(sorted_dates, w_max)
            rand_pool = [
                j for j in sorted_jids[lo:hi] if j not in forbidden and j not in sampled_set
            ]
            if len(rand_pool) < need:
                # Expand backward in time
                rand_pool = [
                    j for j in sorted_jids[:hi] if j not in forbidden and j not in sampled_set
                ]
            if len(rand_pool) < need:
                rand_pool = [
                    j for j in all_j_set if j not in forbidden and j not in sampled_set
                ]
            chosen = rng.sample(rand_pool, min(len(rand_pool), need))
            sampled.extend(chosen)
            sampled_set.update(chosen)

        # Safety pad if ever short
        while len(sampled) < num_neg:
            cand_j = rng.choice(all_j_set)
            if cand_j not in forbidden and cand_j not in sampled_set:
                sampled.append(cand_j)
                sampled_set.add(cand_j)

        eval_u.append(u)
        eval_pos_j.append(pos_j)
        eval_neg_j.append(sampled[:num_neg])

    return (
        np.asarray(eval_u, dtype=np.int64),
        np.asarray(eval_pos_j, dtype=np.int64),
        np.asarray(eval_neg_j, dtype=np.int64),
    )


def build_clean_graph(
    jth_dir: str = DEFAULT_JTH_DIR,
    out_path: str = DEFAULT_OUT_PATH,
    embed_model: str = "BAAI/bge-m3",
    num_eval_neg: int = 100,
    seed: int = 42,
) -> Dict:
    t_start = time.time()
    print("=" * 72)
    print("BUILDING CLEAN 4-ENTITY RECRUITMENT KNOWLEDGE GRAPH (JTH)")
    print("=" * 72)

    cand_df = pd.read_csv(os.path.join(jth_dir, "candidates.csv"))
    jobs_df = pd.read_csv(os.path.join(jth_dir, "jobs.csv"))
    hist_df = pd.read_csv(os.path.join(jth_dir, "history.csv"))
    print(
        f"[1/6] Loaded JTH raw tables: candidates={len(cand_df):,}, "
        f"jobs={len(jobs_df):,}, history={len(hist_df):,}"
    )

    # Filter history to valid candidate_id and job_id present in master tables
    valid_cands = set(cand_df["candidate_id"])
    valid_jobs = set(jobs_df["job_id"])
    hist_df = hist_df[
        hist_df["candidate_id"].isin(valid_cands) & hist_df["job_id"].isin(valid_jobs)
    ].copy()

    # Compute earliest timestamp per trajectory
    hist_df["min_date"] = hist_df[DATE_COLS].apply(pd.to_datetime).min(axis=1)
    hist_df["funnel_weight"] = (
        hist_df["last_stage_reached"].map(FUNNEL_WEIGHT_MAP).fillna(1.0)
    )

    # Deduplicate (candidate_id, job_id) keeping max funnel weight & earliest date
    agg_hist = (
        hist_df.groupby(["candidate_id", "job_id"], as_index=False)
        .agg(
            funnel_weight=("funnel_weight", "max"),
            min_date=("min_date", "min"),
            last_stage=("last_stage_reached", "last"),
        )
        .sort_values("min_date")
        .reset_index(drop=True)
    )
    print(f"[2/6] Unique active (User, Job) interactions from history.csv: {len(agg_hist):,}")

    # Index active users & jobs ONLY (no v1.csv ghost nodes)
    active_user_ids = sorted(agg_hist["candidate_id"].unique().tolist())
    active_job_ids = sorted(agg_hist["job_id"].unique().tolist())
    user2idx = {uid: i for i, uid in enumerate(active_user_ids)}
    job2idx = {jid: i for i, jid in enumerate(active_job_ids)}

    cand_act = cand_df[cand_df["candidate_id"].isin(user2idx)].copy()
    jobs_act = jobs_df[jobs_df["job_id"].isin(job2idx)].copy()

    # Parse skills (4 cols incl. llm_programming_languages) & roles (2 cols)
    user_raw_skills: Dict[int, Set[str]] = {}
    user_raw_roles: Dict[int, Set[str]] = {}
    for _, row in cand_act.iterrows():
        u = user2idx[row["candidate_id"]]
        user_raw_skills[u] = parse_semicolon_tokens(row, SKILL_COLS)
        user_raw_roles[u] = parse_semicolon_tokens(row, ROLE_COLS)

    job_raw_skills: Dict[int, Set[str]] = {}
    job_raw_roles: Dict[int, Set[str]] = {}
    job_date_ord: Dict[int, int] = {}
    jobs_act["job_dt"] = pd.to_datetime(jobs_act["create_date"])
    for _, row in jobs_act.iterrows():
        j = job2idx[row["job_id"]]
        job_raw_skills[j] = parse_semicolon_tokens(row, SKILL_COLS)
        job_raw_roles[j] = parse_semicolon_tokens(row, ROLE_COLS)
        job_date_ord[j] = row["job_dt"].toordinal()

    # Build vocabularies & degree counts
    skill_counter: Counter = Counter()
    role_counter: Counter = Counter()
    for sset in list(user_raw_skills.values()) + list(job_raw_skills.values()):
        for s in sset:
            skill_counter[s] += 1
    for rset in list(user_raw_roles.values()) + list(job_raw_roles.values()):
        for r in rset:
            role_counter[r] += 1

    skill_names = sorted(skill_counter.keys())
    role_names = sorted(role_counter.keys())
    skill2idx = {s: i for i, s in enumerate(skill_names)}
    role2idx = {r: i for i, r in enumerate(role_names)}

    num_users = len(active_user_ids)
    num_jobs = len(active_job_ids)
    num_skills = len(skill_names)
    num_roles = len(role_names)

    # IDF weights: 1 / log(1 + deg), normalized to mean = 1.0
    skill_deg = np.array([skill_counter[s] for s in skill_names], dtype=np.float32)
    role_deg = np.array([role_counter[r] for r in role_names], dtype=np.float32)
    skill_idf = 1.0 / np.log1p(skill_deg)
    skill_idf = (skill_idf / skill_idf.mean()).astype(np.float32)
    role_idf = 1.0 / np.log1p(role_deg)
    role_idf = (role_idf / role_idf.mean()).astype(np.float32)

    print(
        f"[3/6] Indexed 4 entity types (total={num_users + num_jobs + num_skills + num_roles:,}):\n"
        f"      Users={num_users:,}, Jobs={num_jobs:,}, Skills={num_skills:,}, Roles={num_roles:,}"
    )

    # Build attribute edge lists (User/Job -> Skill, User/Job -> Role)
    user_skills: List[List[int]] = [[] for _ in range(num_users)]
    user_roles: List[List[int]] = [[] for _ in range(num_users)]
    for u in range(num_users):
        user_skills[u] = sorted(skill2idx[s] for s in user_raw_skills.get(u, set()))
        user_roles[u] = sorted(role2idx[r] for r in user_raw_roles.get(u, set()))

    job_skills: List[List[int]] = [[] for _ in range(num_jobs)]
    job_roles: List[List[int]] = [[] for _ in range(num_jobs)]
    for j in range(num_jobs):
        job_skills[j] = sorted(skill2idx[s] for s in job_raw_skills.get(j, set()))
        job_roles[j] = sorted(role2idx[r] for r in job_raw_roles.get(j, set()))

    # Convert interactions to indexed tuples: (u, j, weight, date_ord)
    interactions: List[Tuple[int, int, float, int]] = []
    user_all_pos: Dict[int, Set[int]] = {}
    for _, row in agg_hist.iterrows():
        u = user2idx[row["candidate_id"]]
        j = job2idx[row["job_id"]]
        w = float(row["funnel_weight"])
        d_ord = row["min_date"].toordinal()
        interactions.append((u, j, w, d_ord))
        user_all_pos.setdefault(u, set()).add(j)

    # Index jobs by date & by role for time-aware negative sampling
    jobs_sorted_pairs = sorted((job_date_ord[j], j) for j in range(num_jobs))
    all_jobs_by_date = (
        [d for d, _ in jobs_sorted_pairs],
        [j for _, j in jobs_sorted_pairs],
    )
    job_role_index: Dict[int, List[Tuple[int, int]]] = {}
    for d, j in jobs_sorted_pairs:
        for r in job_roles[j]:
            job_role_index.setdefault(r, []).append((d, j))

    # ------------------------------------------------------------------
    # SPLIT A: TEMPORAL COLD-START SPLIT (70% train / 10% val / 20% test)
    # ------------------------------------------------------------------
    n_tot = len(interactions)
    t_cut_train = int(n_tot * 0.70)
    t_cut_val = int(n_tot * 0.80)
    temp_train = interactions[:t_cut_train]
    temp_val = interactions[t_cut_train:t_cut_val]
    temp_test = interactions[t_cut_val:]

    tr_u_set = {x[0] for x in temp_train}
    tr_j_set = {x[1] for x in temp_train}
    te_u_cold = np.mean([x[0] not in tr_u_set for x in temp_test]) * 100
    te_j_cold = np.mean([x[1] not in tr_j_set for x in temp_test]) * 100
    print(
        f"[4/6] Temporal Split: train={len(temp_train):,}, val={len(temp_val):,}, test={len(temp_test):,} "
        f"(Test unseen users={te_u_cold:.1f}%, unseen jobs={te_j_cold:.1f}%)"
    )

    # ------------------------------------------------------------------
    # SPLIT B: WARM LEAVE-LAST-OUT SPLIT (users with >= 2 interactions)
    # ------------------------------------------------------------------
    user_traj: Dict[int, List[Tuple[int, int, float, int]]] = {}
    for item in interactions:
        user_traj.setdefault(item[0], []).append(item)

    warm_train: List[Tuple[int, int, float, int]] = []
    warm_val: List[Tuple[int, int, float, int]] = []
    warm_test: List[Tuple[int, int, float, int]] = []
    for u, traj in user_traj.items():
        # traj is already sorted chronologically
        if len(traj) == 1:
            warm_train.append(traj[0])
        elif len(traj) == 2:
            warm_train.append(traj[0])
            warm_test.append(traj[1])
        else:
            warm_train.extend(traj[:-2])
            warm_val.append(traj[-2])
            warm_test.append(traj[-1])

    w_tr_u = {x[0] for x in warm_train}
    w_tr_j = {x[1] for x in warm_train}
    w_te_j_warm = np.mean([x[1] in w_tr_j for x in warm_test]) * 100
    print(
        f"      Warm LLO Split: train={len(warm_train):,}, val={len(warm_val):,}, test={len(warm_test):,} "
        f"(Test users warm=100.0%, jobs warm={w_te_j_warm:.1f}%)"
    )

    # Sample 100-negative pools for both splits (Val & Test)
    print(f"[5/6] Sampling {num_eval_neg} time-aware negatives per eval pair...")
    temp_val_eval = sample_eval_negatives(
        temp_val, user_all_pos, user_roles, job_role_index, all_jobs_by_date, num_eval_neg, seed + 1
    )
    temp_test_eval = sample_eval_negatives(
        temp_test, user_all_pos, user_roles, job_role_index, all_jobs_by_date, num_eval_neg, seed + 2
    )
    warm_val_eval = sample_eval_negatives(
        warm_val, user_all_pos, user_roles, job_role_index, all_jobs_by_date, num_eval_neg, seed + 3
    )
    warm_test_eval = sample_eval_negatives(
        warm_test, user_all_pos, user_roles, job_role_index, all_jobs_by_date, num_eval_neg, seed + 4
    )

    # Encode Skill & Role text embeddings via BGE-M3
    print(f"[6/6] Computing BGE-M3 text features for {num_skills:,} skills & {num_roles:,} roles...")
    skill_text_emb, role_text_emb = compute_bge_embeddings(
        skill_names, role_names, model_name=embed_model
    )

    # Package clean artifact
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "meta": {
            "embed_model": embed_model,
            "num_users": num_users,
            "num_jobs": num_jobs,
            "num_skills": num_skills,
            "num_roles": num_roles,
            "num_interactions": len(interactions),
            "num_eval_neg": num_eval_neg,
            "funnel_weights": FUNNEL_WEIGHT_MAP,
            "temporal_unseen_user_pct": round(float(te_u_cold), 2),
            "temporal_unseen_job_pct": round(float(te_j_cold), 2),
            "warm_job_warm_pct": round(float(w_te_j_warm), 2),
        },
        "active_user_ids": active_user_ids,
        "active_job_ids": active_job_ids,
        "skill_names": skill_names,
        "role_names": role_names,
        "skill_deg": skill_deg,
        "role_deg": role_deg,
        "skill_idf": skill_idf,
        "role_idf": role_idf,
        "skill_text_emb": skill_text_emb,
        "role_text_emb": role_text_emb,
        "user_skills": user_skills,
        "user_roles": user_roles,
        "job_skills": job_skills,
        "job_roles": job_roles,
        "all_interactions": interactions,
        "splits": {
            "temporal": {
                "train": temp_train,
                "val": temp_val,
                "test": temp_test,
                "val_eval": temp_val_eval,
                "test_eval": temp_test_eval,
            },
            "warm": {
                "train": warm_train,
                "val": warm_val,
                "test": warm_test,
                "val_eval": warm_val_eval,
                "test_eval": warm_test_eval,
            },
        },
    }
    torch.save(payload, out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\n✓ Saved clean graph artifact to: {out_path} ({size_mb:.1f} MB) in {time.time() - t_start:.1f}s")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jth-dir", default=DEFAULT_JTH_DIR)
    parser.add_argument("--out", default=DEFAULT_OUT_PATH)
    parser.add_argument("--embed-model", default="BAAI/bge-m3")
    parser.add_argument("--num-eval-neg", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_clean_graph(
        jth_dir=args.jth_dir,
        out_path=args.out,
        embed_model=args.embed_model,
        num_eval_neg=args.num_eval_neg,
        seed=args.seed,
    )
