#!/usr/bin/env python3
"""[Step 2] Pure PyTorch Graph Neural Network Models for Job Market Knowledge Graph.

Implements two clean pure-PyTorch architectures (no PyTorch Geometric required):
1. VanillaLightGCN (Baseline):
   - Random ID embeddings (64-d) for all 4 entity types (User, Job, Skill, Role)
   - Single unweighted unified normalized adjacency matrix (reproduces original proposal)
2. TextInitRelationLightGCN (Proposed):
   - Text-Initialized Inductive Layer-0:
       * Skill nodes: LayerNorm(Linear(1024 -> 64)(BGE-M3[s])) + regularized delta_s
       * Role nodes : LayerNorm(Linear(1024 -> 64)(BGE-M3[r])) + regularized delta_r
       * User / Job : IDF-weighted aggregate of connected Skill & Role Layer-0 embeddings
                      + zero-initialized regularized collaborative residual delta_u / delta_j
         -> Unseen cold-start users/jobs naturally have delta=0 and start from their exact
            Skill+Role text-projected embedding!
   - Relation-Balanced Multi-Hop Propagation (K layers):
       * Separately normalized sparse matrices A_uj (Train-only funnel-weighted),
         A_sk (IDF-weighted User/Job <-> Skill), A_ro (IDF-weighted User/Job <-> Role).
       * Prevents 11.2x attribute edge dilution and super-node over-smoothing.
   - Inductive Encoder for unseen 2026/Vietnamese skills & VN companies!
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def scipy_to_torch_sparse(mat: sp.coo_matrix, device: torch.device) -> torch.Tensor:
    mat = mat.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((mat.row, mat.col)).astype(np.int64))
    values = torch.from_numpy(mat.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size(mat.shape), device=device).coalesce()


def sym_normalize_adj(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int) -> sp.coo_matrix:
    """Computes symmetric normalized adjacency D^{-1/2} A D^{-1/2} with zero-safe inverse sqrt."""
    if len(rows) == 0:
        return sp.coo_matrix((n, n), dtype=np.float32)
    mat = sp.coo_matrix((vals.astype(np.float32), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    mask = deg > 0
    inv_sqrt[mask] = np.power(deg[mask], -0.5)
    d_inv = sp.diags(inv_sqrt)
    norm = (d_inv @ mat @ d_inv).tocoo()
    return norm


def row_normalize_bipartite(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_rows: int, n_cols: int) -> sp.coo_matrix:
    """Computes row-normalized matrix D_row^{-1} M for inductive attribute pooling."""
    if len(rows) == 0:
        return sp.coo_matrix((n_rows, n_cols), dtype=np.float32)
    mat = sp.coo_matrix((vals.astype(np.float32), (rows, cols)), shape=(n_rows, n_cols)).tocsr()
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.zeros_like(deg, dtype=np.float32)
    mask = deg > 0
    inv[mask] = 1.0 / deg[mask]
    return (sp.diags(inv) @ mat).tocoo()


def build_relation_matrices(
    num_users: int,
    num_jobs: int,
    num_skills: int,
    num_roles: int,
    train_interactions: List[Tuple[int, int, float, int]],
    user_skills: List[List[int]],
    user_roles: List[List[int]],
    job_skills: List[List[int]],
    job_roles: List[List[int]],
    skill_idf: np.ndarray,
    role_idf: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Builds leak-free sparse adjacency and inductive pooling matrices from TRAIN interactions only.

    Node index layout in unified N = U + J + S + R space:
      [0, U)                 : Users
      [U, U+J)               : Jobs
      [U+J, U+J+S)           : Skills
      [U+J+S, U+J+S+R)       : Roles
    """
    off_j = num_users
    off_s = num_users + num_jobs
    off_r = num_users + num_jobs + num_skills
    n_total = off_r + num_roles

    # 1. Interaction edges (Train ONLY -> zero test leakage!)
    uj_r, uj_c, uj_v = [], [], []
    uj_v_unw = []
    for u, j, w, _ in train_interactions:
        uj_r.extend([u, off_j + j])
        uj_c.extend([off_j + j, u])
        uj_v.extend([w, w])
        uj_v_unw.extend([1.0, 1.0])

    # 2. Skill edges (IDF-weighted + unweighted for Vanilla baseline)
    sk_r, sk_c, sk_v, sk_v_unw = [], [], [], []
    u_sk_r, u_sk_c, u_sk_v = [], [], []
    j_sk_r, j_sk_c, j_sk_v = [], [], []

    for u, s_list in enumerate(user_skills):
        for s in s_list:
            w = float(skill_idf[s])
            sk_r.extend([u, off_s + s])
            sk_c.extend([off_s + s, u])
            sk_v.extend([w, w])
            sk_v_unw.extend([1.0, 1.0])
            u_sk_r.append(u)
            u_sk_c.append(s)
            u_sk_v.append(w)

    for j, s_list in enumerate(job_skills):
        for s in s_list:
            w = float(skill_idf[s])
            sk_r.extend([off_j + j, off_s + s])
            sk_c.extend([off_s + s, off_j + j])
            sk_v.extend([w, w])
            sk_v_unw.extend([1.0, 1.0])
            j_sk_r.append(j)
            j_sk_c.append(s)
            j_sk_v.append(w)

    # 3. Role edges (IDF-weighted + unweighted)
    ro_r, ro_c, ro_v, ro_v_unw = [], [], [], []
    u_ro_r, u_ro_c, u_ro_v = [], [], []
    j_ro_r, j_ro_c, j_ro_v = [], [], []

    for u, r_list in enumerate(user_roles):
        for r in r_list:
            w = float(role_idf[r])
            ro_r.extend([u, off_r + r])
            ro_c.extend([off_r + r, u])
            ro_v.extend([w, w])
            ro_v_unw.extend([1.0, 1.0])
            u_ro_r.append(u)
            u_ro_c.append(r)
            u_ro_v.append(w)

    for j, r_list in enumerate(job_roles):
        for r in r_list:
            w = float(role_idf[r])
            ro_r.extend([off_j + j, off_r + r])
            ro_c.extend([off_r + r, off_j + j])
            ro_v.extend([w, w])
            ro_v_unw.extend([1.0, 1.0])
            j_ro_r.append(j)
            j_ro_c.append(r)
            j_ro_v.append(w)

    # Separately normalized relation matrices (Proposed model)
    A_uj = scipy_to_torch_sparse(
        sym_normalize_adj(np.array(uj_r), np.array(uj_c), np.array(uj_v), n_total), device
    )
    A_sk = scipy_to_torch_sparse(
        sym_normalize_adj(np.array(sk_r), np.array(sk_c), np.array(sk_v), n_total), device
    )
    A_ro = scipy_to_torch_sparse(
        sym_normalize_adj(np.array(ro_r), np.array(ro_c), np.array(ro_v), n_total), device
    )

    # Single unified unweighted matrix (Vanilla LightGCN baseline)
    all_r = np.array(uj_r + sk_r + ro_r)
    all_c = np.array(uj_c + sk_c + ro_c)
    all_v = np.array(uj_v_unw + sk_v_unw + ro_v_unw)
    A_unified = scipy_to_torch_sparse(sym_normalize_adj(all_r, all_c, all_v, n_total), device)

    # Inductive pooling matrices for Layer-0 cold-start User/Job embeddings
    P_u_sk = scipy_to_torch_sparse(
        row_normalize_bipartite(np.array(u_sk_r), np.array(u_sk_c), np.array(u_sk_v), num_users, num_skills),
        device,
    )
    P_u_ro = scipy_to_torch_sparse(
        row_normalize_bipartite(np.array(u_ro_r), np.array(u_ro_c), np.array(u_ro_v), num_users, num_roles),
        device,
    )
    P_j_sk = scipy_to_torch_sparse(
        row_normalize_bipartite(np.array(j_sk_r), np.array(j_sk_c), np.array(j_sk_v), num_jobs, num_skills),
        device,
    )
    P_j_ro = scipy_to_torch_sparse(
        row_normalize_bipartite(np.array(j_ro_r), np.array(j_ro_c), np.array(j_ro_v), num_jobs, num_roles),
        device,
    )

    return {
        "A_uj": A_uj,
        "A_sk": A_sk,
        "A_ro": A_ro,
        "A_unified": A_unified,
        "P_u_sk": P_u_sk,
        "P_u_ro": P_u_ro,
        "P_j_sk": P_j_sk,
        "P_j_ro": P_j_ro,
    }


class VanillaLightGCN(nn.Module):
    """Baseline: Standard LightGCN with random ID embeddings on unified unweighted 4-entity graph."""

    def __init__(
        self,
        num_users: int,
        num_jobs: int,
        num_skills: int,
        num_roles: int,
        embed_dim: int = 64,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_jobs = num_jobs
        self.num_skills = num_skills
        self.num_roles = num_roles
        self.n_total = num_users + num_jobs + num_skills + num_roles
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        self.emb = nn.Embedding(self.n_total, embed_dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, mats: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        A = mats["A_unified"]
        h = self.emb.weight
        out = h / (self.num_layers + 1)
        for _ in range(self.num_layers):
            h = torch.sparse.mm(A, h)
            out = out + h / (self.num_layers + 1)

        u_end = self.num_users
        j_end = u_end + self.num_jobs
        s_end = j_end + self.num_skills
        return out[:u_end], out[u_end:j_end], out[j_end:s_end], out[s_end:]

    def bpr_loss(
        self,
        u_emb: torch.Tensor,
        j_emb: torch.Tensor,
        u_idx: torch.Tensor,
        pos_idx: torch.Tensor,
        neg_idx: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        reg_lambda: float = 1e-4,
    ) -> torch.Tensor:
        u_vec = u_emb[u_idx]
        pos_vec = j_emb[pos_idx]
        neg_vec = j_emb[neg_idx]

        pos_scores = (u_vec * pos_vec).sum(dim=-1)
        neg_scores = (u_vec * neg_vec).sum(dim=-1)
        bpr = -F.logsigmoid(pos_scores - neg_scores)
        loss = bpr.mean()

        # L2 regularization on Layer-0 embeddings
        off_j = self.num_users
        reg = (
            self.emb.weight[u_idx].pow(2).sum()
            + self.emb.weight[off_j + pos_idx].pow(2).sum()
            + self.emb.weight[off_j + neg_idx].pow(2).sum()
        ) / len(u_idx)
        return loss + reg_lambda * reg


class TextInitRelationLightGCN(nn.Module):
    """Proposed Model: Text-Initialized Relation-Weighted Inductive LightGCN.

    Key innovations over Vanilla LightGCN:
    1. BGE-M3 text projection initializes Skill & Role nodes -> solves OOV 2026/VN skills.
    2. Cold-start-safe Layer-0 for Users & Jobs: IDF-weighted Skill+Role pooling + zero-init residual.
    3. Separate relation-balanced propagation (A_uj, A_sk, A_ro) with learnable relation weights
       -> solves 11.2x attribute-edge dilution and super-node over-smoothing.
    4. Funnel-weighted BPR loss -> preserves Offer (3.0) > Interview (2.0) > Shortlist (1.0) > Applied (0.5).
    """

    def __init__(
        self,
        num_users: int,
        num_jobs: int,
        skill_text_emb: np.ndarray,
        role_text_emb: np.ndarray,
        embed_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_jobs = num_jobs
        self.num_skills = skill_text_emb.shape[0]
        self.num_roles = role_text_emb.shape[0]
        self.text_dim = skill_text_emb.shape[1]
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        # Frozen BGE-M3 text feature buffers
        self.register_buffer("skill_text", torch.from_numpy(skill_text_emb.astype(np.float32)))
        self.register_buffer("role_text", torch.from_numpy(role_text_emb.astype(np.float32)))

        # Learnable inductive text projections (1024 -> 64)
        self.skill_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.text_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.role_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.text_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Small zero-initialized residuals so unseen nodes default purely to inductive projection
        self.skill_res = nn.Parameter(torch.zeros(self.num_skills, embed_dim))
        self.role_res = nn.Parameter(torch.zeros(self.num_roles, embed_dim))
        self.user_res = nn.Parameter(torch.zeros(num_users, embed_dim))
        self.job_res = nn.Parameter(torch.zeros(num_jobs, embed_dim))

        # Learnable balance between Skill vs Role in Layer-0 inductive pooling
        self.attr_mix_logit = nn.Parameter(torch.tensor(0.8))  # sigmoid(0.8) ~ 0.69 skill, 0.31 role

        # Learnable relation propagation weights (uj, sk, ro) initialized to prioritize User-Job funnel
        self.rel_logits = nn.Parameter(torch.tensor([0.7, 0.2, -0.3]))

        # Learnable layer combination weights (k=0..K)
        self.layer_logits = nn.Parameter(torch.zeros(num_layers + 1))

    def get_relation_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = F.softmax(self.rel_logits, dim=0)
        return w[0], w[1], w[2]

    def build_layer0(self, mats: Dict[str, torch.Tensor]) -> torch.Tensor:
        s0 = self.skill_proj(self.skill_text) + self.skill_res
        r0 = self.role_proj(self.role_text) + self.role_res

        beta = torch.sigmoid(self.attr_mix_logit)
        u0_ind = beta * torch.sparse.mm(mats["P_u_sk"], s0) + (1.0 - beta) * torch.sparse.mm(mats["P_u_ro"], r0)
        j0_ind = beta * torch.sparse.mm(mats["P_j_sk"], s0) + (1.0 - beta) * torch.sparse.mm(mats["P_j_ro"], r0)

        u0 = u0_ind + self.user_res
        j0 = j0_ind + self.job_res
        return torch.cat([u0, j0, s0, r0], dim=0)

    def propagate(self, mats: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.build_layer0(mats)
        layer_w = F.softmax(self.layer_logits, dim=0)
        w_uj, w_sk, w_ro = self.get_relation_weights()

        out = layer_w[0] * h
        for k in range(1, self.num_layers + 1):
            h = (
                w_uj * torch.sparse.mm(mats["A_uj"], h)
                + w_sk * torch.sparse.mm(mats["A_sk"], h)
                + w_ro * torch.sparse.mm(mats["A_ro"], h)
            )
            out = out + layer_w[k] * h

        u_end = self.num_users
        j_end = u_end + self.num_jobs
        s_end = j_end + self.num_skills
        return out[:u_end], out[u_end:j_end], out[j_end:s_end], out[s_end:]

    def bpr_loss(
        self,
        u_emb: torch.Tensor,
        j_emb: torch.Tensor,
        u_idx: torch.Tensor,
        pos_idx: torch.Tensor,
        neg_idx: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        reg_lambda: float = 1e-3,
    ) -> torch.Tensor:
        # Cosine-scaled dot product keeps embedding norms well-behaved for both link pred & clustering
        u_vec = F.normalize(u_emb[u_idx], dim=-1)
        pos_vec = F.normalize(j_emb[pos_idx], dim=-1)
        neg_vec = F.normalize(j_emb[neg_idx], dim=-1)

        temp = 8.0
        pos_scores = temp * (u_vec * pos_vec).sum(dim=-1)
        neg_scores = temp * (u_vec * neg_vec).sum(dim=-1)
        bpr = -F.logsigmoid(pos_scores - neg_scores)

        if weights is not None:
            # Normalize weights to mean 1.0 per batch
            w_norm = weights / weights.mean().clamp(min=1e-6)
            loss = (bpr * w_norm).mean()
        else:
            loss = bpr.mean()

        # L2 regularization on ID residuals (encourages strong inductive projection + prevents overfitting)
        reg = (
            self.user_res[u_idx].pow(2).mean()
            + self.job_res[pos_idx].pow(2).mean()
            + self.job_res[neg_idx].pow(2).mean()
            + self.skill_res.pow(2).mean()
            + self.role_res.pow(2).mean()
        )
        return loss + reg_lambda * reg

    @torch.no_grad()
    def encode_unseen_skills(self, bge_vectors: np.ndarray) -> np.ndarray:
        """Inductively projects unseen 2026 / Vietnamese skills (1024-d BGE-M3) into 64-d GNN space."""
        self.eval()
        device = self.skill_text.device
        x = torch.from_numpy(bge_vectors.astype(np.float32)).to(device)
        z = self.skill_proj(x)
        return F.normalize(z, dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_unseen_roles(self, bge_vectors: np.ndarray) -> np.ndarray:
        """Inductively projects unseen role labels (1024-d BGE-M3) into 64-d GNN space."""
        self.eval()
        device = self.role_text.device
        x = torch.from_numpy(bge_vectors.astype(np.float32)).to(device)
        z = self.role_proj(x)
        return F.normalize(z, dim=-1).cpu().numpy()
