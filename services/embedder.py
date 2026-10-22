from typing import List, Dict, Any, Union, Tuple
from sentence_transformers import SentenceTransformer
import os

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")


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
    if title := data.get("title"):
        parts.append(f"Title: {title}")
    if company := data.get("company_name"):
        parts.append(f"Company: {company}")
    if skills := data.get("skills"):
        if isinstance(skills, list):
            skills = ", ".join(skills)
        parts.append(f"Skills: {skills}")
    if role := data.get("role_category"):
        parts.append(f"Role: {role}")
    if level := data.get("job_level"):
        parts.append(f"Level: {level}")
    if exp := data.get("experience"):
        parts.append(f"Experience: {exp}")
    if loc := data.get("locations"):
        if isinstance(loc, list):
            loc = ", ".join(loc)
        parts.append(f"Location: {loc}")
    if reqs := (data.get("requirements_text") or "").strip():
        parts.append(f"Requirements: {reqs[:400]}")
    elif desc := (data.get("description_text") or "").strip():
        parts.append(f"Description: {desc[:400]}")

    return "\n".join(parts)


class JobEmbedder:
    """Batch embedder for job postings using SentenceTransformer."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        self.dim = dim_fn()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generates dense embeddings for a list of strings."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [list(vec) for vec in embeddings]

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string for semantic cosine / KNN search."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
        vec = self.model.encode(
            query.strip(),
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return list(vec)

    def embed_jobs(
        self,
        jobs: List[Union[Dict[str, Any], Any]],
        batch_size: int = 32,
    ) -> List[Tuple[Union[Dict[str, Any], Any], List[float], str]]:
        """Formats and embeds jobs, returning (job, embedding_vector, formatted_text) tuples."""
        texts = [format_job_text(job) for job in jobs]
        vectors = self.embed_texts(texts, batch_size=batch_size)
        return list(zip(jobs, vectors, texts))
