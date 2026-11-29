import logging
from typing import Any, Optional, Set
import redis
from crawler.storage.sqlite_storage import SQLiteStorage

logger = logging.getLogger(__name__)


class RedisDeduplicator:
    """
    High-performance, atomic deduplication engine powered by Redis.
    Uses Redis Sets to track composite job IDs: {source}:{original_id}.
    Provides in-memory fallback if Redis is unavailable.
    """

    DEFAULT_REDIS_URL = "redis://localhost:6379/0"
    DEFAULT_SET_KEY = "crawled_job_ids"

    def __init__(
        self,
        redis_url: Optional[str] = None,
        set_key: str = DEFAULT_SET_KEY,
        enabled: bool = True,
        host: Optional[str] = None,
        port: Optional[int] = None,
        db: Optional[int] = None,
    ):
        if redis_url is None:
            h = host or "localhost"
            p = port or 6379
            d = db or 0
            self.redis_url = f"redis://{h}:{p}/{d}"
        else:
            self.redis_url = redis_url

        self.set_key = set_key
        self.enabled = enabled
        self._client: Optional[redis.Redis] = None
        self._fallback_memory_set: Set[str] = set()

        if self.enabled:
            self._connect()

    def _connect(self) -> None:
        try:
            client = redis.Redis.from_url(self.redis_url, decode_responses=True)
            client.ping()
            self._client = client
            logger.info(f"Connected to Redis at {self.redis_url} for deduplication.")
        except Exception as e:
            logger.warning(
                f"Could not connect to Redis at {self.redis_url}: {e}. "
                "Falling back to in-memory set deduplication."
            )
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    def is_seen(self, job_id: str) -> bool:
        """
        Pre-check if a job ID has already been crawled.
        Returns True if the ID exists in Redis or fallback memory.
        """
        if not job_id:
            return False

        if self._client:
            try:
                return bool(self._client.sismember(self.set_key, job_id))
            except Exception as e:
                logger.warning(f"Redis sismember error for {job_id}: {e}")

        return job_id in self._fallback_memory_set

    def add_id(self, job_id: str) -> bool:
        """
        Atomically records a job ID.
        Returns True if the ID was newly added, False if it was already present.
        """
        if not job_id:
            return False

        if self._client:
            try:
                added = self._client.sadd(self.set_key, job_id)
                return bool(added == 1)
            except Exception as e:
                logger.warning(f"Redis sadd error for {job_id}: {e}")

        if job_id in self._fallback_memory_set:
            return False
        self._fallback_memory_set.add(job_id)
        return True

    def sync_from_storage(self, db_storage: Any) -> int:
        """
        Pre-populates Redis set with existing job IDs stored in the database.
        Ensures cross-run persistence across PostgreSQL or SQLite.
        """
        existing_ids = db_storage.get_existing_ids()
        if not existing_ids:
            return 0

        if self._client:
            try:
                # Add in batches to avoid overwhelming redis in single command
                batch_size = 1000
                ids_list = list(existing_ids)
                for i in range(0, len(ids_list), batch_size):
                    batch = ids_list[i : i + batch_size]
                    self._client.sadd(self.set_key, *batch)
                logger.info(f"Synced {len(existing_ids)} existing IDs from database into Redis set '{self.set_key}'.")
            except Exception as e:
                logger.warning(f"Failed to sync database IDs to Redis: {e}")

        self._fallback_memory_set.update(existing_ids)
        return len(existing_ids)

    def sync_from_sqlite(self, db_storage: Any) -> int:
        """Backward-compatible alias for sync_from_storage."""
        return self.sync_from_storage(db_storage)

    def count(self) -> int:
        """Returns total number of tracked job IDs."""
        if self._client:
            try:
                return int(self._client.scard(self.set_key))
            except Exception as e:
                logger.warning(f"Redis scard error: {e}")

        return len(self._fallback_memory_set)

    def clear(self) -> None:
        """Flushes the tracked IDs."""
        if self._client:
            try:
                self._client.delete(self.set_key)
            except Exception as e:
                logger.warning(f"Redis delete error: {e}")
        self._fallback_memory_set.clear()
