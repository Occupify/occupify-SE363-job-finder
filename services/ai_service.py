#!/usr/bin/env python3
"""[Served AI] Embedding Service - FastAPI microservice for batch NLP vector inference.

Designed for Spark Structured Streaming micro-batch inference and application queries.
"""

from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.embedder import JobEmbedder, format_job_text

app = FastAPI(
    title="Occupify AI Embedding Service",
    description="Served AI microservice generating dense semantic embeddings for jobs and candidate profiles.",
    version="1.0.0",
)

# Global model instance
embedder: Optional[JobEmbedder] = None


@app.on_event("startup")
def load_model():
    global embedder
    embedder = JobEmbedder()


class TextBatchRequest(BaseModel):
    texts: List[str] = Field(..., description="List of raw strings to embed")
    batch_size: int = Field(32, description="Batch size for vector encoding")


class JobBatchRequest(BaseModel):
    jobs: List[Dict[str, Any]] = Field(..., description="List of raw job objects or dicts")
    batch_size: int = Field(32, description="Batch size for vector encoding")


class QueryRequest(BaseModel):
    query: str = Field(..., description="Single search query or skill phrase")


class BatchResponse(BaseModel):
    vectors: List[List[float]]
    dimension: int
    count: int


class QueryResponse(BaseModel):
    vector: List[float]
    dimension: int


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "ai_embedding_service",
        "model": embedder.model_name if embedder else "unloaded",
        "dimension": embedder.dim if embedder else None,
    }


@app.post("/embed", response_model=BatchResponse)
def embed_batch(req: TextBatchRequest):
    """Embed a micro-batch of strings (e.g. called from Spark Structured Streaming)."""
    if not embedder:
        raise HTTPException(status_code=503, detail="Embedder not initialized")
    if not req.texts:
        return BatchResponse(vectors=[], dimension=embedder.dim, count=0)

    vectors = embedder.embed_texts(req.texts, batch_size=req.batch_size)
    return BatchResponse(vectors=vectors, dimension=embedder.dim, count=len(vectors))


@app.post("/embed/jobs", response_model=BatchResponse)
def embed_jobs_batch(req: JobBatchRequest):
    """Formats jobs and embeds them into dense vectors."""
    if not embedder:
        raise HTTPException(status_code=503, detail="Embedder not initialized")
    if not req.jobs:
        return BatchResponse(vectors=[], dimension=embedder.dim, count=0)

    texts = [format_job_text(j) for j in req.jobs]
    vectors = embedder.embed_texts(texts, batch_size=req.batch_size)
    return BatchResponse(vectors=vectors, dimension=embedder.dim, count=len(vectors))


@app.post("/embed/query", response_model=QueryResponse)
def embed_query_endpoint(req: QueryRequest):
    """Embed a search query for vector cosine KNN search."""
    if not embedder:
        raise HTTPException(status_code=503, detail="Embedder not initialized")
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    vector = embedder.embed_query(req.query)
    return QueryResponse(vector=vector, dimension=embedder.dim)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("services.ai_service:app", host="0.0.0.0", port=8001, reload=True)
