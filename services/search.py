from typing import List, Dict, Any, Optional, Union
from services.embedder import JobEmbedder
from services.storage.pgvector_storage import PgVectorStorage


class JobSearcher:
    """Semantic search engine using text embedding and pgvector cosine KNN query with filtering."""

    def __init__(
        self,
        embedder: Optional[JobEmbedder] = None,
        pg_storage: Optional[PgVectorStorage] = None,
    ):
        self.embedder = embedder or JobEmbedder()
        self.pg_storage = pg_storage or PgVectorStorage(dim=self.embedder.dim)

    def search(
        self,
        query: str,
        top_k: int = 10,
        level: Optional[str] = None,
        locations: Optional[Union[str, List[str]]] = None,
        platforms: Optional[Union[str, List[str]]] = None,
    ) -> List[str]:
        """Embeds text, queries pgvector with cosine distance KNN and location/level/platform filters."""
        query_vector = self.embedder.embed_query(query)
        matches = self.pg_storage.query_knn_cosine(
            query_vector,
            top_k=top_k,
            level=level,
            locations=locations,
            platforms=platforms,
        )
        return [m["id"] for m in matches]

    def search_with_details(
        self,
        query: str,
        top_k: int = 10,
        level: Optional[str] = None,
        locations: Optional[Union[str, List[str]]] = None,
        platforms: Optional[Union[str, List[str]]] = None,
    ) -> List[Dict[str, Any]]:
        """Performs cosine KNN search with location/level/platform filters and returns matching records."""
        query_vector = self.embedder.embed_query(query)
        return self.pg_storage.query_knn_cosine(
            query_vector,
            top_k=top_k,
            level=level,
            locations=locations,
            platforms=platforms,
        )


def search_similar_job_ids(
    query: str,
    top_k: int = 10,
    level: Optional[str] = None,
    locations: Optional[Union[str, List[str]]] = None,
    platforms: Optional[Union[str, List[str]]] = None,
) -> List[str]:
    """Helper function to embed query and return list of top matching job IDs."""
    searcher = JobSearcher()
    return searcher.search(query=query, top_k=top_k, level=level, locations=locations, platforms=platforms)
