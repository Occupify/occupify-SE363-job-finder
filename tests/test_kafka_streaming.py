import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import httpx
import pytest
from kafka.consumer.fetcher import ConsumerRecord
from kafka.structs import TopicPartition


def make_record(
    value: Any,
    *,
    topic: str = "job-posting-stream",
    partition: int = 0,
    offset: int = 0,
    key: Optional[bytes] = None,
) -> ConsumerRecord:
    return ConsumerRecord(
        topic=topic,
        partition=partition,
        offset=offset,
        timestamp=0,
        timestamp_type=0,
        key=key,
        value=value,
        headers=[],
        checksum=None,
        serialized_key_size=-1,
        serialized_value_size=-1,
        serialized_header_size=-1,
    )


class FakeKafkaConsumer:
    def __init__(self, polls: List[Dict[TopicPartition, List[ConsumerRecord]]], on_commit=None):
        self._polls = list(polls)
        self._on_commit = on_commit
        self.commit_calls = 0
        self.closed = False
        self.poll_calls = 0

    def poll(self, timeout_ms: int = 1000):
        self.poll_calls += 1
        if self._polls:
            return self._polls.pop(0)
        return {}

    def commit(self, offsets=None):
        self.commit_calls += 1
        if self._on_commit:
            self._on_commit()

    def close(self):
        self.closed = True


class FakeKafkaProducer:
    def __init__(self):
        self.sent: List[Dict[str, Any]] = []
        self.flushed = 0
        self.closed = False

    def send(self, topic: str, key=None, value=None):
        self.sent.append({"topic": topic, "key": key, "value": value})
        fut = MagicMock()
        fut.get.return_value = None
        return fut

    def flush(self):
        self.flushed += 1

    def close(self):
        self.closed = True


class FakeEmbedder:
    def __init__(self, vector: Optional[List[float]] = None):
        self.vector = vector or [0.1, 0.2, 0.3]
        self.calls: List[List[Dict[str, Any]]] = []

    def embed_jobs(self, jobs: List[Dict[str, Any]], batch_size: int = 64):
        self.calls.append(jobs)
        return [(job, list(self.vector), f"Title: {job.get('title', '')}") for job in jobs]


class FakeStorage:
    def __init__(self, fail_times: int = 0, timeline: Optional[List[str]] = None):
        self.fail_times = fail_times
        self.attempts = 0
        self.saved_batches: List[List[Any]] = []
        self.timeline = timeline if timeline is not None else []

    def save_batch(self, records):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            self.timeline.append(f"save_failed_{self.attempts}")
            raise RuntimeError(f"Transient DB error #{self.attempts}")
        self.timeline.append("save_ok")
        self.saved_batches.append(list(records))
        return len(records)


def test_valid_microbatch_embeds_saves_and_commits_after_db_write():
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 0)
    records = [
        make_record(
            json.dumps({"id": "job:1", "title": "Senior Python Engineer", "skills": ["Python"]}).encode("utf-8"),
            offset=10,
        ),
        make_record(
            json.dumps({"id": "job:2", "title": "Data Engineer", "skills": ["Kafka", "Spark"]}).encode("utf-8"),
            offset=11,
        ),
    ]
    timeline: List[str] = []
    fake_consumer = FakeKafkaConsumer(
        polls=[{tp: records}],
        on_commit=lambda: timeline.append("commit"),
    )
    fake_dlq = FakeKafkaProducer()
    fake_storage = FakeStorage(timeline=timeline)
    fake_embedder = FakeEmbedder(vector=[0.25, 0.75])

    worker = JobStreamConsumer(
        batch_size=2,
        max_messages=2,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=fake_storage,
        embedder=fake_embedder,
    )
    worker.run()

    assert len(fake_storage.saved_batches) == 1
    assert len(fake_storage.saved_batches[0]) == 2
    assert fake_storage.saved_batches[0][0][0]["id"] == "job:1"
    assert fake_storage.saved_batches[0][0][1] == [0.25, 0.75]
    assert timeline == ["save_ok", "commit"]
    assert fake_consumer.commit_calls == 1
    assert fake_dlq.sent == []
    assert fake_consumer.closed is True
    assert fake_dlq.closed is True
    assert worker.metrics["messages_processed"] == 2
    assert worker.metrics["batches_processed"] == 1


def test_transient_db_failure_retries_without_premature_commit_then_succeeds():
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 0)
    records = [
        make_record(json.dumps({"id": "job:10", "title": "ML Engineer"}).encode("utf-8"), offset=0),
    ]
    timeline: List[str] = []
    fake_consumer = FakeKafkaConsumer(
        polls=[{tp: records}],
        on_commit=lambda: timeline.append("commit"),
    )
    fake_dlq = FakeKafkaProducer()
    fake_storage = FakeStorage(fail_times=2, timeline=timeline)
    fake_embedder = FakeEmbedder()
    sleep_calls: List[float] = []

    worker = JobStreamConsumer(
        batch_size=1,
        max_messages=1,
        max_retries=3,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=fake_storage,
        embedder=fake_embedder,
        sleep_fn=sleep_calls.append,
    )
    worker.run()

    assert fake_storage.attempts == 3
    assert sleep_calls == pytest.approx([0.2, 0.4])
    assert timeline == ["save_failed_1", "save_failed_2", "save_ok", "commit"]
    assert fake_consumer.commit_calls == 1
    assert fake_dlq.sent == []
    assert worker.metrics["retries_total"] == 2


def test_exhausted_db_retries_routes_batch_to_dlq_and_commits():
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 1)
    records = [
        make_record(json.dumps({"id": "job:20", "title": "DevOps"}).encode("utf-8"), partition=1, offset=5),
        make_record(json.dumps({"id": "job:21", "title": "SRE"}).encode("utf-8"), partition=1, offset=6),
    ]
    fake_consumer = FakeKafkaConsumer(polls=[{tp: records}])
    fake_dlq = FakeKafkaProducer()
    fake_storage = FakeStorage(fail_times=10)
    fake_embedder = FakeEmbedder()
    sleep_calls: List[float] = []

    worker = JobStreamConsumer(
        batch_size=2,
        max_messages=2,
        max_retries=3,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=fake_storage,
        embedder=fake_embedder,
        sleep_fn=sleep_calls.append,
    )
    worker.run()

    assert fake_storage.attempts == 4
    assert sleep_calls == pytest.approx([0.2, 0.4, 0.8])
    assert len(fake_dlq.sent) == 2
    for idx, dlq_item in enumerate(fake_dlq.sent):
        assert dlq_item["topic"] == "job-posting-dlq"
        payload = dlq_item["value"]
        assert set(["raw_payload", "error", "failed_at", "topic", "partition", "offset"]).issubset(payload.keys())
        assert payload["topic"] == "job-posting-stream"
        assert payload["partition"] == 1
        assert payload["offset"] == 5 + idx
    assert fake_consumer.commit_calls == 1
    assert worker.metrics["messages_dlq"] == 2


def test_malformed_payloads_and_missing_required_fields_route_to_dlq():
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 0)
    records = [
        make_record(b"\xff\xfe\xfd", offset=0),
        make_record(b"{bad json", offset=1),
        make_record(json.dumps({"title": "Missing ID"}).encode("utf-8"), offset=2),
        make_record(json.dumps({"id": "job:empty-title", "title": "   "}).encode("utf-8"), offset=3),
        make_record(json.dumps({"id": "job:valid", "title": "Platform Engineer"}).encode("utf-8"), offset=4),
    ]
    fake_consumer = FakeKafkaConsumer(polls=[{tp: records}])
    fake_dlq = FakeKafkaProducer()
    fake_storage = FakeStorage()
    fake_embedder = FakeEmbedder()

    worker = JobStreamConsumer(
        batch_size=32,
        max_messages=5,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=fake_storage,
        embedder=fake_embedder,
    )
    worker.run()

    assert len(fake_dlq.sent) == 4
    assert [d["value"]["offset"] for d in fake_dlq.sent] == [0, 1, 2, 3]
    for dlq_item in fake_dlq.sent:
        assert dlq_item["topic"] == "job-posting-dlq"
        val = dlq_item["value"]
        assert val["raw_payload"]
        assert val["error"]
        assert val["failed_at"]
        assert val["topic"] == "job-posting-stream"
        assert val["partition"] == 0

    assert len(fake_storage.saved_batches) == 1
    assert len(fake_storage.saved_batches[0]) == 1
    assert fake_storage.saved_batches[0][0][0]["id"] == "job:valid"
    assert fake_consumer.commit_calls == 1


def test_ai_service_url_http_success_and_fallback_to_local_embedder(monkeypatch):
    from streaming.job_consumer import JobStreamConsumer
    from services.embedder import format_job_text

    tp = TopicPartition("job-posting-stream", 0)
    job_dict = {"id": "job:ai-1", "title": "AI Engineer", "company_name": "Occupify"}

    # 1. HTTP call succeeds -> uses AI service vectors and skips local embedder
    monkeypatch.setenv("AI_SERVICE_URL", "http://localhost:8001/")
    post_calls: List[Dict[str, Any]] = []

    class SuccessHTTP:
        def post(self, url, json=None, timeout=None):
            post_calls.append({"url": url, "json": json, "timeout": timeout})
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"vectors": [[0.9, 0.1]], "dimension": 2, "count": 1}
            return resp

    local_embedder = FakeEmbedder(vector=[0.0, 1.0])
    storage_ok = FakeStorage()
    consumer_ok = FakeKafkaConsumer(polls=[{tp: [make_record(json.dumps(job_dict).encode("utf-8"), offset=0)]}])

    worker_ok = JobStreamConsumer(
        batch_size=1,
        max_messages=1,
        consumer=consumer_ok,
        dlq_producer=FakeKafkaProducer(),
        storage=storage_ok,
        embedder=local_embedder,
        http_client=SuccessHTTP(),
    )
    worker_ok.run()

    assert len(post_calls) == 1
    assert post_calls[0]["url"] == "http://localhost:8001/embed/jobs"
    assert post_calls[0]["json"] == {"jobs": [job_dict]}
    assert post_calls[0]["timeout"] == 10.0
    assert local_embedder.calls == []
    saved_job, saved_vec, saved_text = storage_ok.saved_batches[0][0]
    assert saved_job == job_dict
    assert saved_vec == [0.9, 0.1]
    assert saved_text == format_job_text(job_dict)

    # 2. HTTP timeout -> falls back cleanly to local JobEmbedder
    class FailingHTTP:
        def post(self, url, json=None, timeout=None):
            raise httpx.ConnectTimeout("timed out")

    storage_fb = FakeStorage()
    consumer_fb = FakeKafkaConsumer(polls=[{tp: [make_record(json.dumps(job_dict).encode("utf-8"), offset=1)]}])
    worker_fb = JobStreamConsumer(
        batch_size=1,
        max_messages=1,
        consumer=consumer_fb,
        dlq_producer=FakeKafkaProducer(),
        storage=storage_fb,
        embedder=local_embedder,
        http_client=FailingHTTP(),
    )
    worker_fb.run()

    assert len(local_embedder.calls) == 1
    assert storage_fb.saved_batches[0][0][1] == [0.0, 1.0]
    assert worker_fb.metrics["ai_service_fallbacks"] == 1


def test_graceful_shutdown_drains_partial_batch_commits_and_closes():
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 0)
    records = [
        make_record(json.dumps({"id": "job:s1", "title": "QA Engineer"}).encode("utf-8"), offset=0),
        make_record(json.dumps({"id": "job:s2", "title": "Product Manager"}).encode("utf-8"), offset=1),
    ]
    fake_storage = FakeStorage()
    fake_dlq = FakeKafkaProducer()
    fake_embedder = FakeEmbedder()

    worker = None

    class StoppingConsumer(FakeKafkaConsumer):
        def poll(self, timeout_ms=1000):
            res = super().poll(timeout_ms=timeout_ms)
            if self.poll_calls == 1 and worker is not None:
                worker.stop()
            return res

    fake_consumer = StoppingConsumer(polls=[{tp: records}])
    worker = JobStreamConsumer(
        batch_size=32,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=fake_storage,
        embedder=fake_embedder,
    )
    worker.run()

    assert len(fake_storage.saved_batches) == 1
    assert len(fake_storage.saved_batches[0]) == 2
    assert fake_consumer.commit_calls == 1
    assert fake_consumer.closed is True
    assert fake_dlq.closed is True


def test_idle_timeout_exits_cleanly():
    from streaming.job_consumer import JobStreamConsumer

    fake_consumer = FakeKafkaConsumer(polls=[{}, {}, {}])
    fake_dlq = FakeKafkaProducer()
    worker = JobStreamConsumer(
        idle_timeout_sec=0.05,
        poll_timeout_ms=10,
        consumer=fake_consumer,
        dlq_producer=fake_dlq,
        storage=FakeStorage(),
        embedder=FakeEmbedder(),
    )
    worker.run()

    assert fake_consumer.closed is True
    assert fake_dlq.closed is True


def test_structured_logging_emits_json_events(caplog):
    from streaming.job_consumer import JobStreamConsumer

    tp = TopicPartition("job-posting-stream", 0)
    records = [
        make_record(b"{bad", offset=0),
        make_record(json.dumps({"id": "job:log1", "title": "Backend Dev"}).encode("utf-8"), offset=1),
    ]
    worker = JobStreamConsumer(
        batch_size=32,
        max_messages=2,
        consumer=FakeKafkaConsumer(polls=[{tp: records}]),
        dlq_producer=FakeKafkaProducer(),
        storage=FakeStorage(),
        embedder=FakeEmbedder(),
        entry_point="cli",
        run_id="test-run-123",
    )

    with caplog.at_level(logging.INFO, logger="streaming.job_consumer"):
        worker.run()

    events = [json.loads(rec.message) for rec in caplog.records if rec.name == "streaming.job_consumer"]
    event_names = [e["event"] for e in events]
    assert "invalid_message_dlq" in event_names
    assert "batch_processed" in event_names
    for evt in events:
        assert evt["entryPoint"] == "cli"
        assert evt["requestId"] == "test-run-123"


def test_producer_postgres_source_fetches_and_closes_producer(monkeypatch):
    from producer import produce_jobs as produce_mod

    fake_producer = FakeKafkaProducer()
    monkeypatch.setattr(produce_mod, "create_kafka_producer", lambda bs: fake_producer)

    mock_storage_instance = MagicMock()
    mock_storage_instance.get_all_jobs.return_value = [
        {
            "id": "pg:1",
            "title": "PostgreSQL Engineer",
            "embedding": [0.1, 0.2],
            "embedded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
        {
            "id": "pg:2",
            "title": "Kafka Engineer",
            "embedding": None,
            "embedded_at": None,
        },
    ]

    import services.storage.pgvector_storage as pg_mod

    monkeypatch.setattr(pg_mod, "PgVectorStorage", lambda: mock_storage_instance)

    produce_mod.produce_jobs(
        bootstrap_servers="localhost:9092",
        topic="job-posting-stream",
        source="postgres",
        interval=0.0,
        limit=5,
    )

    mock_storage_instance.get_all_jobs.assert_called_once_with(limit=5)
    assert len(fake_producer.sent) == 2
    assert fake_producer.sent[0]["key"] == "pg:1"
    assert "embedding" not in fake_producer.sent[0]["value"]
    assert fake_producer.sent[0]["value"]["embedded_at"] == "2026-01-01T00:00:00+00:00"
    assert fake_producer.flushed >= 2
    assert fake_producer.closed is True


def test_cli_parse_args():
    from streaming.job_consumer import parse_args

    args = parse_args([
        "--bootstrap-servers", "kafka:9092",
        "--topic", "custom-topic",
        "--dlq-topic", "custom-dlq",
        "--group-id", "custom-group",
        "--batch-size", "16",
        "--max-messages", "100",
        "--idle-timeout-sec", "5.5",
    ])
    assert args.bootstrap_servers == "kafka:9092"
    assert args.topic == "custom-topic"
    assert args.dlq_topic == "custom-dlq"
    assert args.group_id == "custom-group"
    assert args.batch_size == 16
    assert args.max_messages == 100
    assert args.idle_timeout_sec == 5.5
