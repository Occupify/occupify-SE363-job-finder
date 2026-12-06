from typing import List, Dict, Any, Union, Tuple, Optional
from sentence_transformers import SentenceTransformer
import os
import torch

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
_MODEL_CACHE: Dict[Tuple[str, str], SentenceTransformer] = {}


def format_job_text(job: Union[Dict[str, Any], Any]) -> str:
    """Formats job posting into a concise, high-signal representation for embedding."""
    if hasattr(job, "to_flat_dict"):
        data = job.to_flat_dict()
    elif hasattr(job, "model_dump"):
        data = job.model_dump()
    elif hasattr(job, "dict"):
        data = job.dict()
    else:
        data = dict(job)

    parts = []
    if title := (data.get("title") or data.get("Tieu_De") or data.get("Ten_Cong_Viec")):
        parts.append(f"Title: {title}")
    if company := (data.get("company_name") or data.get("Cong_Ty")):
        parts.append(f"Company: {company}")
    if skills := (data.get("skills") or data.get("Ky_Nang")):
        if isinstance(skills, list):
            skills = ", ".join(skills)
        parts.append(f"Skills: {skills}")
    if role := (data.get("role_category") or data.get("Nganh_Nghe")):
        parts.append(f"Role: {role}")
    if level := (data.get("job_level") or data.get("Cap_Bac")):
        parts.append(f"Level: {level}")
    if exp := (data.get("experience") or data.get("Kinh_Nghiem")):
        parts.append(f"Experience: {exp}")
    if loc := (data.get("locations") or data.get("Dia_Diem")):
        if isinstance(loc, list):
            loc = ", ".join(loc)
        parts.append(f"Location: {loc}")
    if reqs := (data.get("requirements_text") or data.get("Yeu_Cau") or "").strip():
        parts.append(f"Requirements: {reqs[:400]}")
    elif desc := (data.get("description_text") or data.get("Mo_Ta") or "").strip():
        parts.append(f"Description: {desc[:400]}")

    return "\n".join(parts)


class JobEmbedder:
    """Batch embedder for job postings using SentenceTransformer with automatic GPU acceleration."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache_key = (model_name, target_device)
        if cache_key in _MODEL_CACHE:
            self.device = target_device
            self.model = _MODEL_CACHE[cache_key]
        else:
            try:
                self.model = SentenceTransformer(model_name, device=target_device)
                self.device = target_device
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                target_device = "cpu"
                cache_key = (model_name, target_device)
                self.device = target_device
                self.model = _MODEL_CACHE.get(cache_key) or SentenceTransformer(model_name, device="cpu")
            _MODEL_CACHE[cache_key] = self.model
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        self.dim = dim_fn()

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Generates dense embeddings for a list of strings."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            device=self.device,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string for semantic cosine / KNN search."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
        vec = self.model.encode(
            query.strip(),
            show_progress_bar=False,
            normalize_embeddings=True,
            device=self.device,
        )
        return vec.tolist()

    def embed_jobs(
        self,
        jobs: List[Union[Dict[str, Any], Any]],
        batch_size: int = 64,
    ) -> List[Tuple[Union[Dict[str, Any], Any], List[float], str]]:
        """Formats and embeds jobs, returning (job, embedding_vector, formatted_text) tuples."""
        texts = [format_job_text(job) for job in jobs]
        vectors = self.embed_texts(texts, batch_size=batch_size)
        return list(zip(jobs, vectors, texts))
