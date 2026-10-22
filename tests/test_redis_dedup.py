from crawler.storage.redis_dedup import RedisDeduplicator
from crawler.storage.sqlite_storage import SQLiteStorage
from crawler.models.job import JobPosting


def test_redis_dedup_basic():
    dedup = RedisDeduplicator()
    # Test adding and checking
    test_id = "test:unit_job_1"
    assert dedup.add_id(test_id) is True
    assert dedup.is_seen(test_id) is True
    # Duplicate addition should return False
    assert dedup.add_id(test_id) is False

    # Check non-existent ID
    assert dedup.is_seen("test:non_existent_999") is False

    # Cleanup
    if dedup.is_connected:
        dedup._client.srem(dedup.set_key, test_id)


def test_redis_dedup_fallback():
    # Test deduplicator with disabled redis (in-memory mode)
    dedup = RedisDeduplicator(enabled=False)
    assert not dedup.is_connected
    assert dedup.add_id("mem:1") is True
    assert dedup.is_seen("mem:1") is True
    assert dedup.add_id("mem:1") is False
    assert dedup.is_seen("mem:2") is False


def test_redis_dedup_sync_from_sqlite(tmp_path):
    db_file = tmp_path / "test_sync.db"
    storage = SQLiteStorage(db_file)
    job = JobPosting(
        id="sync:job_100",
        source="vietnamworks",
        original_id="100",
        url="https://example.com/100",
        title="Python Engineer",
        company_name="Sync Corp",
    )
    storage.save_job(job)

    dedup = RedisDeduplicator(enabled=False)  # in-memory test
    synced = dedup.sync_from_sqlite(storage)
    assert synced == 1
    assert dedup.is_seen("sync:job_100") is True
