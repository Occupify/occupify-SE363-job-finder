#!/usr/bin/env python3
"""[Step 3] Training & 3-Pillar Evaluation Suite for Job Market GNN.

Evaluates 5 models on identical 100-negative time-aware evaluation pools across TWO splits:
  Split A: Temporal Cold-Start Split (70% train / 10% val / 20% test chronologically)
  Split B: Warm Leave-Last-Out Split (100% warm users with >= 2 interactions)

Baselines vs Proposed:
  1. Random
  2. IDF-Weighted Skill+Role Overlap (Co-occurrence / Jaccard)
  3. BGE-M3 Zero-Shot (IDF-weighted attribute cosine)
  4. Vanilla LightGCN (random ID init, single unweighted unified graph)
  5. Text-Init Relation-Weighted LightGCN (Proposed)

Outputs:
  - evaluation/results/graph_gnn_metrics.json
  - ml_training/graph/artifacts/text_init_lightgcn_full.pt (trained on full history for VN Market Graph)
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score,
    calinski_harabasz_score,
    roc_auc_score,
    silhouette_score,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Allow running both as module and standalone script
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_training.graph.model import (
    TextInitRelationLightGCN,
    VanillaLightGCN,
    build_relation_matrices,
)

DEFAULT_GRAPH_DATA = os.path.join(os.path.dirname(__file__), "artifacts", "graph_data.pt")
DEFAULT_METRICS_OUT = os.path.join(REPO_ROOT, "evaluation", "results", "graph_gnn_metrics.json")
DEFAULT_CKPT_OUT = os.path.join(os.path.dirname(__file__), "artifacts", "text_init_lightgcn_full.pt")


def compute_link_prediction_metrics(
    pos_scores: np.ndarray, neg_scores: np.ndarray, k: int = 10
) -> Dict[str, float]:
    """Computes ROC-AUC, AP, Recall@K, NDCG@K, MRR on (M,) pos and (M, N_neg) neg score arrays."""
    m, n_neg = neg_scores.shape
    # Global AUC / AP
    y_true = np.concatenate([np.ones(m, dtype=np.int32), np.zeros(m * n_neg, dtype=np.int32)])
    y_score = np.concatenate([pos_scores, neg_scores.ravel()])
    auc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))

    # Per-query ranking metrics (1 positive vs N_neg negatives)
    # Rank (1-indexed): count strictly greater + 0.5 * ties + 1 (tie-safe)
    greater = (neg_scores > pos_scores[:, None]).sum(axis=1)
    equal = (neg_scores == pos_scores[:, None]).sum(axis=1)
    ranks = greater + 0.5 * equal + 1.0  # (M,)

    recall_k = float(np.mean(ranks <= k))
    ndcg_k = float(np.mean(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)))
    mrr = float(np.mean(1.0 / ranks))

    return {
        "roc_auc": round(auc, 4),
        "ap": round(ap, 4),
        f"recall@{k}": round(recall_k, 4),
        f"ndcg@{k}": round(ndcg_k, 4),
        "mrr": round(mrr, 4),
    }


def eval_embeddings(
    u_emb: np.ndarray,
    j_emb: np.ndarray,
    eval_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    use_cosine: bool = True,
) -> Dict[str, float]:
    eval_u, eval_pos_j, eval_neg_j = eval_tuple
    if use_cosine:
        u_n = u_emb / np.clip(np.linalg.norm(u_emb, axis=1, keepdims=True), 1e-8, None)
        j_n = j_emb / np.clip(np.linalg.norm(j_emb, axis=1, keepdims=True), 1e-8, None)
    else:
        u_n, j_n = u_emb, j_emb

    u_vecs = u_n[eval_u]  # (M, D)
    pos_scores = np.sum(u_vecs * j_n[eval_pos_j], axis=1)  # (M,)
    # Batch neg scoring to keep memory tiny
    m, n_neg = eval_neg_j.shape
    neg_scores = np.empty((m, n_neg), dtype=np.float32)
    bs = 1024
    for start in range(0, m, bs):
        end = min(start + bs, m)
        uv = u_vecs[start:end, None, :]  # (B, 1, D)
        jv = j_n[eval_neg_j[start:end]]  # (B, N_neg, D)
        neg_scores[start:end] = np.sum(uv * jv, axis=-1)
    return compute_link_prediction_metrics(pos_scores, neg_scores, k=10)


def eval_random_baseline(eval_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray], seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    eval_u, _, eval_neg_j = eval_tuple
    pos_scores = rng.random(len(eval_u)).astype(np.float32)
    neg_scores = rng.random(eval_neg_j.shape).astype(np.float32)
    return compute_link_prediction_metrics(pos_scores, neg_scores, k=10)


def eval_cooccurrence_baseline(
    data: Dict, eval_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Dict[str, float]:
    """IDF-weighted Skill + Role Jaccard similarity (vectorized sparse baseline)."""
    import scipy.sparse as sp

    meta = data["meta"]
    n_u, n_j = meta["num_users"], meta["num_jobs"]
    n_s, n_r = meta["num_skills"], meta["num_roles"]
    sk_idf = data["skill_idf"]
    ro_idf = data["role_idf"]

    def make_bin_csr(lists, n_rows, n_cols, weights):
        rows, cols, vals = [], [], []
        for i, lst in enumerate(lists):
            for c in lst:
                rows.append(i)
                cols.append(c)
                vals.append(float(weights[c]))
        return sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.float32)

    # Binary presence weighted by sqrt(idf) so dot product = sum_{inter} idf(k)
    sqrt_sk = np.sqrt(sk_idf)
    sqrt_ro = np.sqrt(ro_idf)
    U_sk = make_bin_csr(data["user_skills"], n_u, n_s, sqrt_sk)
    J_sk = make_bin_csr(data["job_skills"], n_j, n_s, sqrt_sk)
    U_ro = make_bin_csr(data["user_roles"], n_u, n_r, sqrt_ro)
    J_ro = make_bin_csr(data["job_roles"], n_j, n_r, sqrt_ro)

    u_sk_sum = np.asarray(U_sk.multiply(U_sk).sum(axis=1)).ravel()
    j_sk_sum = np.asarray(J_sk.multiply(J_sk).sum(axis=1)).ravel()
    u_ro_sum = np.asarray(U_ro.multiply(U_ro).sum(axis=1)).ravel()
    j_ro_sum = np.asarray(J_ro.multiply(J_ro).sum(axis=1)).ravel()

    # Precompute full sparse dot products only for needed pairs via chunked dense matmul
    eval_u, eval_pos_j, eval_neg_j = eval_tuple
    m, n_neg = eval_neg_j.shape

    def batch_jaccard(u_arr, j_arr):
        sk_inter = np.asarray(U_sk[u_arr].multiply(J_sk[j_arr]).sum(axis=1)).ravel()
        sk_union = np.maximum(u_sk_sum[u_arr] + j_sk_sum[j_arr] - sk_inter, 1e-8)
        sk_sim = np.where((u_sk_sum[u_arr] + j_sk_sum[j_arr]) > 0, sk_inter / sk_union, 0.0)

        ro_inter = np.asarray(U_ro[u_arr].multiply(J_ro[j_arr]).sum(axis=1)).ravel()
        ro_union = np.maximum(u_ro_sum[u_arr] + j_ro_sum[j_arr] - ro_inter, 1e-8)
        ro_sim = np.where((u_ro_sum[u_arr] + j_ro_sum[j_arr]) > 0, ro_inter / ro_union, 0.0)
        return (0.7 * sk_sim + 0.3 * ro_sim).astype(np.float32)

    pos_scores = batch_jaccard(eval_u, eval_pos_j)
    # Score all M x n_neg in vectorized chunks
    neg_scores = np.empty((m, n_neg), dtype=np.float32)
    u_rep = np.repeat(eval_u, n_neg)
    j_flat = eval_neg_j.ravel()
    bs = 50000
    flat_out = np.empty(len(u_rep), dtype=np.float32)
    for start in range(0, len(u_rep), bs):
        end = min(start + bs, len(u_rep))
        flat_out[start:end] = batch_jaccard(u_rep[start:end], j_flat[start:end])
    neg_scores = flat_out.reshape(m, n_neg)
    return compute_link_prediction_metrics(pos_scores, neg_scores, k=10)


def eval_bge_zeroshot_baseline(
    data: Dict, eval_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Dict[str, float]:
    """Zero-shot BGE-M3 cosine similarity using IDF-weighted average of Skill & Role text embeddings."""
    sk_emb = data["skill_text_emb"]
    ro_emb = data["role_text_emb"]
    sk_idf = data["skill_idf"]
    ro_idf = data["role_idf"]
    dim = sk_emb.shape[1]

    def pool_entities(sk_lists, ro_lists):
        out = np.zeros((len(sk_lists), dim), dtype=np.float32)
        for i, (sks, ros) in enumerate(zip(sk_lists, ro_lists)):
            v_sk = np.zeros(dim, dtype=np.float32)
            if sks:
                w = sk_idf[sks]
                v_sk = (sk_emb[sks] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-8)
            v_ro = np.zeros(dim, dtype=np.float32)
            if ros:
                w = ro_idf[ros]
                v_ro = (ro_emb[ros] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-8)
            v = 0.7 * v_sk + 0.3 * v_ro
            norm = np.linalg.norm(v)
            if norm > 1e-8:
                out[i] = v / norm
        return out

    u_emb = pool_entities(data["user_skills"], data["user_roles"])
    j_emb = pool_entities(data["job_skills"], data["job_roles"])
    return eval_embeddings(u_emb, j_emb, eval_tuple, use_cosine=True)


def train_gnn_model(
    model_type: str,
    data: Dict,
    train_interactions: List[Tuple[int, int, float, int]],
    val_eval: Tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 16384,
    lr: float = 1e-2,
    embed_dim: int = 64,
    num_layers: int = 2,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = data["meta"]
    num_users = meta["num_users"]
    num_jobs = meta["num_jobs"]
    num_skills = meta["num_skills"]
    num_roles = meta["num_roles"]

    mats = build_relation_matrices(
        num_users=num_users,
        num_jobs=num_jobs,
        num_skills=num_skills,
        num_roles=num_roles,
        train_interactions=train_interactions,
        user_skills=data["user_skills"],
        user_roles=data["user_roles"],
        job_skills=data["job_skills"],
        job_roles=data["job_roles"],
        skill_idf=data["skill_idf"],
        role_idf=data["role_idf"],
        device=device,
    )

    if model_type == "vanilla":
        model = VanillaLightGCN(
            num_users=num_users,
            num_jobs=num_jobs,
            num_skills=num_skills,
            num_roles=num_roles,
            embed_dim=embed_dim,
            num_layers=3,
        ).to(device)
        use_weights = False
        reg_lambda = 1e-4
        use_cosine = False
    else:
        model = TextInitRelationLightGCN(
            num_users=num_users,
            num_jobs=num_jobs,
            skill_text_emb=data["skill_text_emb"],
            role_text_emb=data["role_text_emb"],
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=0.1,
        ).to(device)
        use_weights = True
        reg_lambda = 2e-3
        use_cosine = True

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Prepare training tensors & user positive sets for clean negative sampling
    tr_u = np.array([x[0] for x in train_interactions], dtype=np.int64)
    tr_j = np.array([x[1] for x in train_interactions], dtype=np.int64)
    tr_w = np.array([x[2] for x in train_interactions], dtype=np.float32)

    user_train_pos: Dict[int, set] = {}
    for u, j in zip(tr_u, tr_j):
        user_train_pos.setdefault(int(u), set()).add(int(j))

    n_train = len(tr_u)
    best_val_ndcg = -1.0
    best_state = None
    best_epoch = 0
    loss_history = []
    rng = np.random.default_rng(seed)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bu = tr_u[idx]
            bp = tr_j[idx]
            bw = tr_w[idx]

            # Dynamic negative sampling (guaranteed not a known positive of u)
            bn = rng.integers(0, num_jobs, size=len(bu), dtype=np.int64)
            for i in range(len(bu)):
                pos_set = user_train_pos.get(int(bu[i]))
                if pos_set:
                    while int(bn[i]) in pos_set:
                        bn[i] = rng.integers(0, num_jobs)

            u_t = torch.from_numpy(bu).to(device)
            p_t = torch.from_numpy(bp).to(device)
            n_t = torch.from_numpy(bn).to(device)
            w_t = torch.from_numpy(bw).to(device) if use_weights else None

            optimizer.zero_grad()
            u_emb, j_emb, _, _ = model.propagate(mats)
            loss = model.bpr_loss(u_emb, j_emb, u_t, p_t, n_t, weights=w_t, reg_lambda=reg_lambda)
            loss.backward()
            optimizer.step()

            ep_loss += float(loss.item())
            n_steps += 1

        avg_loss = ep_loss / max(n_steps, 1)
        loss_history.append(round(avg_loss, 4))

        # Validate every 10 epochs (and final epoch)
        if val_eval is not None and (ep % 10 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                u_e, j_e, _, _ = model.propagate(mats)
                val_m = eval_embeddings(
                    u_e.cpu().numpy(), j_e.cpu().numpy(), val_eval, use_cosine=use_cosine
                )
            if val_m["ndcg@10"] > best_val_ndcg:
                best_val_ndcg = val_m["ndcg@10"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"    [{model_type:<8}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | "
                f"val_auc={val_m['roc_auc']:.4f} val_ndcg@10={val_m['ndcg@10']:.4f} val_rec@10={val_m['recall@10']:.4f}",
                flush=True,
            )
        elif val_eval is None and (ep % 15 == 0 or ep == epochs):
            print(f"    [{model_type:<8}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f}", flush=True)

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs

    model.eval()
    with torch.no_grad():
        u_e, j_e, s_e, r_e = model.propagate(mats)
        embeddings = (
            u_e.cpu().numpy(),
            j_e.cpu().numpy(),
            s_e.cpu().numpy(),
            r_e.cpu().numpy(),
        )

    extra = {"train_time_sec": round(elapsed, 2), "best_epoch": best_epoch, "loss_history": loss_history}
    if isinstance(model, TextInitRelationLightGCN):
        w_uj, w_sk, w_ro = [round(float(x), 4) for x in model.get_relation_weights()]
        extra["learned_relation_weights"] = {"user_job": w_uj, "skill": w_sk, "role": w_ro}
        extra["learned_attr_mix_skill"] = round(float(torch.sigmoid(model.attr_mix_logit).item()), 4)
        extra["learned_layer_weights"] = [round(float(x), 4) for x in F.softmax(model.layer_logits, dim=0)]

    return model, mats, embeddings, extra


def evaluate_skill_clustering(
    skill_emb: np.ndarray,
    skill_deg: np.ndarray,
    data: Dict,
    min_deg: int = 20,
    n_clusters: int = 8,
    knn_k: int = 10,
) -> Dict[str, float]:
    """Pillar 2: Measures Silhouette, Calinski-Harabasz, kNN Graph Modularity & Intra-Role Cohesion."""
    mask = skill_deg >= min_deg
    emb = skill_emb[mask].astype(np.float32)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    idx_map = np.where(mask)[0]

    # 1. K-Means Silhouette & Calinski-Harabasz
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(emb)
    sil = float(silhouette_score(emb, labels, metric="cosine"))
    ch = float(calinski_harabasz_score(emb, labels))

    # 2. Top-k cosine kNN Skill Bridge Graph Modularity
    sim_mat = emb @ emb.T
    np.fill_diagonal(sim_mat, -1.0)
    G = nx.Graph()
    n = len(emb)
    G.add_nodes_from(range(n))
    for i in range(n):
        top_nbrs = np.argpartition(sim_mat[i], -knn_k)[-knn_k:]
        for j in top_nbrs:
            w = float(max(sim_mat[i, j], 0.0))
            if w > 0:
                G.add_edge(i, int(j), weight=w)
    comms = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
    modularity = float(nx.algorithms.community.modularity(G, comms, weight="weight"))

    # 3. Intra-Role vs Inter-Role Skill Cohesion Margin
    # Map each core skill to its most strongly associated JTH role (weighted by job co-occurrence)
    role_names = data["role_names"]
    role_skill_counts = np.zeros((len(role_names), len(skill_deg)), dtype=np.float32)
    for j_sks, j_ros in zip(data["job_skills"], data["job_roles"]):
        for r in j_ros:
            for s in j_sks:
                role_skill_counts[r, s] += 1.0
    # Ignore super-generic "software engineer" when assigning primary specialty role
    if "software engineer" in role_names:
        role_skill_counts[role_names.index("software engineer"), :] *= 0.1

    primary_roles = []
    valid_local = []
    for loc_i, orig_s in enumerate(idx_map):
        col = role_skill_counts[:, orig_s]
        if col.max() >= 3:
            primary_roles.append(int(col.argmax()))
            valid_local.append(loc_i)
    primary_roles_arr = np.array(primary_roles)
    sub_sim = sim_mat[np.ix_(valid_local, valid_local)]
    same_mask = (primary_roles_arr[:, None] == primary_roles_arr[None, :]) & ~np.eye(
        len(valid_local), dtype=bool
    )
    diff_mask = primary_roles_arr[:, None] != primary_roles_arr[None, :]
    intra_sim = float(sub_sim[same_mask].mean()) if same_mask.any() else 0.0
    inter_sim = float(sub_sim[diff_mask].mean()) if diff_mask.any() else 0.0

    return {
        "core_skills_count": int(n),
        "silhouette_cosine": round(sil, 4),
        "calinski_harabasz": round(ch, 2),
        "knn_modularity": round(modularity, 4),
        "num_communities": len(comms),
        "intra_role_skill_sim": round(intra_sim, 4),
        "inter_role_skill_sim": round(inter_sim, 4),
        "role_cohesion_margin": round(intra_sim - inter_sim, 4),
    }


def extract_sample_skill_bridges(
    skill_emb: np.ndarray,
    skill_names: List[str],
    skill_deg: np.ndarray,
    query_skills: List[str],
    top_k: int = 5,
    min_deg: int = 15,
) -> Dict[str, List[Dict]]:
    norm = skill_emb / np.clip(np.linalg.norm(skill_emb, axis=1, keepdims=True), 1e-8, None)
    name2idx = {s: i for i, s in enumerate(skill_names)}
    valid_mask = skill_deg >= min_deg
    out = {}
    for qs in query_skills:
        if qs not in name2idx:
            continue
        qi = name2idx[qs]
        sims = norm @ norm[qi]
        sims[qi] = -2.0
        sims[~valid_mask] = -2.0
        top_idx = np.argsort(sims)[::-1][:top_k]
        out[qs] = [
            {
                "skill": skill_names[int(i)],
                "gnn_similarity": round(float(sims[int(i)]), 4),
                "jth_degree": int(skill_deg[int(i)]),
            }
            for i in top_idx
        ]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-data", default=DEFAULT_GRAPH_DATA)
    parser.add_argument("--metrics-out", default=DEFAULT_METRICS_OUT)
    parser.add_argument("--ckpt-out", default=DEFAULT_CKPT_OUT)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"JOB MARKET GNN TRAINING & 3-PILLAR EVALUATION (device={device})")
    print("=" * 72)

    data = torch.load(args.graph_data, map_location="cpu", weights_only=False)
    meta = data["meta"]
    print(
        f"Loaded graph_data.pt: Users={meta['num_users']:,}, Jobs={meta['num_jobs']:,}, "
        f"Skills={meta['num_skills']:,}, Roles={meta['num_roles']:,}, "
        f"Interactions={meta['num_interactions']:,}"
    )

    results = {"meta": meta, "pillar1_link_prediction": {}, "pillar2_embedding_quality": {}}

    # ------------------------------------------------------------------
    # PILLAR 1: LINK PREDICTION ON TEMPORAL COLD-START & WARM SPLITS
    # ------------------------------------------------------------------
    best_temporal_epoch = args.epochs
    for split_name in ["temporal", "warm"]:
        print(f"\n{'=' * 72}")
        print(f"PILLAR 1 — SPLIT: {split_name.upper()} (100 negatives/query)")
        print("=" * 72)
        sp_data = data["splits"][split_name]
        train_edges = sp_data["train"]
        val_eval = sp_data["val_eval"]
        test_eval = sp_data["test_eval"]

        split_res = {}

        # 1. Random
        split_res["random"] = eval_random_baseline(test_eval, seed=args.seed)
        print(f"  1. Random            : {split_res['random']}")

        # 2. IDF Skill+Role Co-occurrence
        split_res["cooccurrence_idf_jaccard"] = eval_cooccurrence_baseline(data, test_eval)
        print(f"  2. Co-occurrence IDF : {split_res['cooccurrence_idf_jaccard']}")

        # 3. BGE-M3 Zero-Shot
        split_res["bge_m3_zeroshot"] = eval_bge_zeroshot_baseline(data, test_eval)
        print(f"  3. BGE-M3 Zero-Shot  : {split_res['bge_m3_zeroshot']}")

        # 4. Vanilla LightGCN (Baseline)
        print("\n  Training 4. Vanilla LightGCN (unweighted unified graph, random ID init)...", flush=True)
        _, _, (vu, vj, vs, _), v_extra = train_gnn_model(
            model_type="vanilla",
            data=data,
            train_interactions=train_edges,
            val_eval=val_eval,
            device=device,
            epochs=args.epochs,
            lr=2e-2,
            embed_dim=args.embed_dim,
            seed=args.seed,
        )
        split_res["vanilla_lightgcn"] = {
            **eval_embeddings(vu, vj, test_eval, use_cosine=False),
            "train_time_sec": v_extra["train_time_sec"],
            "best_epoch": v_extra["best_epoch"],
        }
        print(f"  4. Vanilla LightGCN  : {split_res['vanilla_lightgcn']}", flush=True)

        # 5. Text-Init Relation-Weighted LightGCN (Proposed)
        print("\n  Training 5. Text-Init Relation-Weighted LightGCN (Proposed)...", flush=True)
        _, _, (pu, pj, ps, _), p_extra = train_gnn_model(
            model_type="proposed",
            data=data,
            train_interactions=train_edges,
            val_eval=val_eval,
            device=device,
            epochs=args.epochs,
            lr=1e-2,
            embed_dim=args.embed_dim,
            num_layers=2,
            seed=args.seed,
        )
        split_res["text_init_relation_lightgcn"] = {
            **eval_embeddings(pu, pj, test_eval, use_cosine=True),
            **{k: v for k, v in p_extra.items() if k != "loss_history"},
        }
        print(f"  5. Proposed GNN      : {split_res['text_init_relation_lightgcn']}")

        results["pillar1_link_prediction"][split_name] = split_res

        if split_name == "temporal":
            best_temporal_epoch = max(15, int(p_extra["best_epoch"]))
            # Evaluate Pillar 2 on temporal-split embeddings (unbiased comparison)
            print(f"\n{'=' * 72}")
            print("PILLAR 2 — SKILL ECOSYSTEM CLUSTERING & ROLE COHESION")
            print("=" * 72)
            p2 = {
                "bge_m3_zeroshot": evaluate_skill_clustering(
                    data["skill_text_emb"], data["skill_deg"], data
                ),
                "vanilla_lightgcn": evaluate_skill_clustering(vs, data["skill_deg"], data),
                "text_init_relation_lightgcn": evaluate_skill_clustering(
                    ps, data["skill_deg"], data
                ),
            }
            for name, m in p2.items():
                print(f"  {name:<30}: {m}")
            results["pillar2_embedding_quality"] = p2

    # ------------------------------------------------------------------
    # TRAIN FINAL FULL-HISTORY CHECKPOINT FOR VN MARKET GRAPH PROJECTION
    # ------------------------------------------------------------------
    print(f"\n{'=' * 72}")
    print(f"TRAINING FULL-HISTORY PRODUCTION GNN ({best_temporal_epoch} epochs) FOR VN MARKET GRAPH")
    print("=" * 72)
    full_model, _, (_, _, full_s_emb, full_r_emb), full_extra = train_gnn_model(
        model_type="proposed",
        data=data,
        train_interactions=data["all_interactions"],
        val_eval=None,
        device=device,
        epochs=best_temporal_epoch,
        lr=1e-2,
        embed_dim=args.embed_dim,
        num_layers=2,
        seed=args.seed,
    )

    sample_bridges = extract_sample_skill_bridges(
        full_s_emb,
        data["skill_names"],
        data["skill_deg"],
        query_skills=["fastapi", "pytorch", "docker", "apache spark", "react", "spring boot", "postgresql"],
        top_k=5,
    )
    results["jth_sample_skill_bridges"] = sample_bridges
    results["full_model_params"] = {
        k: v for k, v in full_extra.items() if k != "loss_history"
    }

    os.makedirs(os.path.dirname(args.ckpt_out), exist_ok=True)
    torch.save(
        {
            "state_dict": full_model.state_dict(),
            "meta": meta,
            "embed_dim": args.embed_dim,
            "num_layers": 2,
            "skill_names": data["skill_names"],
            "role_names": data["role_names"],
            "skill_deg": data["skill_deg"],
            "role_deg": data["role_deg"],
            "skill_idf": data["skill_idf"],
            "role_idf": data["role_idf"],
            "skill_gnn_emb": full_s_emb,
            "role_gnn_emb": full_r_emb,
            "extra": full_extra,
        },
        args.ckpt_out,
    )
    print(f"\n✓ Saved full GNN checkpoint to: {args.ckpt_out}")

    os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved 3-pillar evaluation metrics to: {args.metrics_out}")


if __name__ == "__main__":
    main()
