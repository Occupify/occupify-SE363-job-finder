#!/usr/bin/env python3
"""Kafka Streaming Consumer: Micro-batch embeds job postings and upserts into PgVector."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from services.embedder import format_job_text

logger = logging.getLogger(__name__)


class JobStreamConsumer:
    """Consumes job postings from Kafka, generates embeddings, and upserts to PgVector."""

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "job-posting-stream",
        dlq_topic: str = "job-posting-dlq",
        group_id: str = "occupify-pgvector-indexer",
        batch_size: int = 32,
        poll_timeout_ms: int = 1000,
        max_retries: int = 3,
        base_retry_delay_sec: float = 0.2,
        ai_service_url: Optional[str] = None,
        consumer: Optional[Any] = None,
        dlq_producer: Optional[Any] = None,
        storage: Optional[Any] = None,
        embedder: Optional[Any] = None,
        http_client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        max_messages: Optional[int] = None,
        idle_timeout_sec: Optional[float] = None,
        entry_point: str = "cli",
        run_id: Optional[str] = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.dlq_topic = dlq_topic
        self.group_id = group_id
        self.batch_size = max(1, int(batch_size))
        self.poll_timeout_ms = int(poll_timeout_ms)
        self.max_retries = max(0, int(max_retries))
        self.base_retry_delay_sec = float(base_retry_delay_sec)
        self._explicit_ai_service_url = ai_service_url
        self._consumer = consumer
        self._dlq_producer = dlq_producer
        self._storage = storage
        self._embedder = embedder
        self.http_client = http_client
        self._sleep_fn = sleep_fn
        self.max_messages = max_messages
        self.idle_timeout_sec = idle_timeout_sec
        self.entry_point = entry_point
        self.run_id = run_id or uuid.uuid4().hex[:12]

        self._stop_requested = False
        self.metrics: Dict[str, Any] = {
            "batches_processed": 0,
            "messages_processed": 0,
            "messages_dlq": 0,
            "retries_total": 0,
            "ai_service_fallbacks": 0,
            "last_batch_latency_ms": 0.0,
        }

    def _log_event(self, level: int, event: str, **fields: Any) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": logging.getLevelName(level),
            "event": event,
            "entryPoint": self.entry_point,
            "requestId": self.run_id,
            **fields,
        }
        logger.log(level, json.dumps(payload, ensure_ascii=False, default=str))

    def _sleep(self, seconds: float) -> None:
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
        else:
            time.sleep(seconds)

    def _resolve_ai_service_url(self) -> str:
        raw = (
            self._explicit_ai_service_url
            if self._explicit_ai_service_url is not None
            else os.getenv("AI_SERVICE_URL", "")
        )
        return raw.strip().rstrip("/")

    def _get_consumer(self) -> Any:
        if self._consumer is None:
            from kafka import KafkaConsumer

            self._consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                enable_auto_commit=False,
                auto_offset_reset="earliest",
                max_poll_records=self.batch_size,
                value_deserializer=None,
            )
        return self._consumer

    def _get_dlq_producer(self) -> Any:
        if self._dlq_producer is None:
            from kafka import KafkaProducer

            self._dlq_producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v, ensure_ascii=False, default=str).encode("utf-8"),
                key_serializer=lambda k: str(k).encode("utf-8") if k else None,
            )
        return self._dlq_producer

    def _get_storage(self) -> Any:
        if self._storage is None:
            from services.storage.pgvector_storage import PgVectorStorage

            self._storage = PgVectorStorage()
        return self._storage

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from services.embedder import JobEmbedder

            self._embedder = JobEmbedder()
        return self._embedder

    def stop(self) -> None:
        """Signal the consumer loop to drain the current batch and exit cleanly."""
        if not self._stop_requested:
            self._stop_requested = True
            self._log_event(logging.INFO, "shutdown_requested", topic=self.topic, group_id=self.group_id)

    def _decode_and_validate(self, record: Any) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
        value = getattr(record, "value", None)
        if value is None:
            return None, "", "Empty payload: value is None"

        if isinstance(value, (bytes, bytearray)):
            raw_bytes = bytes(value)
            try:
                raw_payload = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                return None, raw_bytes.decode("utf-8", errors="replace"), f"UnicodeDecodeError: {exc}"
            try:
                data = json.loads(raw_payload)
            except json.JSONDecodeError as exc:
                return None, raw_payload, f"JSONDecodeError: {exc}"
        elif isinstance(value, str):
            raw_payload = value
            try:
                data = json.loads(raw_payload)
            except json.JSONDecodeError as exc:
                return None, raw_payload, f"JSONDecodeError: {exc}"
        elif isinstance(value, dict):
            data = value
            raw_payload = json.dumps(value, ensure_ascii=False, default=str)
        else:
            return None, repr(value), f"Unsupported payload type: {type(value).__name__}"

        if not isinstance(data, dict):
            return None, raw_payload, f"Invalid payload: expected JSON object, got {type(data).__name__}"

        job_id = data.get("id")
        if job_id is None or isinstance(job_id, bool) or not str(job_id).strip():
            return None, raw_payload, "Missing or empty required field: id"
        if len(str(job_id).strip()) > 128:
            return None, raw_payload, "Field exceeds max length (128): id"

        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return None, raw_payload, "Missing or empty required field: title"

        return data, raw_payload, None

    def _send_to_dlq(self, record: Any, error: str, raw_payload: str) -> None:
        dlq_producer = self._get_dlq_producer()
        dlq_payload = {
            "raw_payload": raw_payload,
            "error": error,
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "topic": getattr(record, "topic", self.topic),
            "partition": getattr(record, "partition", None),
            "offset": getattr(record, "offset", None),
        }
        raw_key = getattr(record, "key", None)
        if isinstance(raw_key, (bytes, bytearray)):
            key_val: Optional[str] = bytes(raw_key).decode("utf-8", errors="replace")
        elif raw_key is not None:
            key_val = str(raw_key)
        else:
            key_val = None

        try:
            future = dlq_producer.send(self.dlq_topic, key=key_val, value=dlq_payload)
            if future is not None and hasattr(future, "get"):
                future.get(timeout=10)
            if hasattr(dlq_producer, "flush"):
                dlq_producer.flush()
            self.metrics["messages_dlq"] += 1
        except Exception as exc:
            self._log_event(
                logging.ERROR,
                "dlq_send_failed",
                dlq_topic=self.dlq_topic,
                error=str(exc),
            )

    def _commit_records(self, consumer: Any, records: Sequence[Any]) -> None:
        """Commit explicit offsets for only the processed/DLQ'd records when supported."""
        if not records:
            consumer.commit()
            return
        try:
            from kafka.structs import OffsetAndMetadata, TopicPartition
            offsets: Dict[Any, Any] = {}
            for rec in records:
                tp_topic = getattr(rec, "topic", None)
                tp_part = getattr(rec, "partition", None)
                rec_off = getattr(rec, "offset", None)
                if tp_topic is not None and tp_part is not None and rec_off is not None:
                    tp = TopicPartition(tp_topic, int(tp_part))
                    next_off = int(rec_off) + 1
                    prev = offsets.get(tp)
                    if prev is None or next_off > prev.offset:
                        offsets[tp] = OffsetAndMetadata(next_off, "")
            if offsets:
                consumer.commit(offsets=offsets)
                return
        except TypeError:
            pass
        consumer.commit()

    def _embed_jobs(self, jobs: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[float], str]]:
        ai_url = self._resolve_ai_service_url()
        if ai_url:
            try:
                post_fn = self.http_client.post if self.http_client is not None else httpx.post
                response = post_fn(
                    f"{ai_url}/embed/jobs",
                    json={"jobs": jobs},
                    timeout=10.0,
                )
                response.raise_for_status()
                body = response.json()
                vectors = body.get("vectors")
                if not isinstance(vectors, list) or len(vectors) != len(jobs):
                    raise ValueError(
                        f"AI service vector count mismatch: expected {len(jobs)}, got {len(vectors) if isinstance(vectors, list) else type(vectors).__name__}"
                    )
                return [(job, vector, format_job_text(job)) for job, vector in zip(jobs, vectors)]
            except Exception as exc:
                self.metrics["ai_service_fallbacks"] += 1
                self._log_event(
                    logging.WARNING,
                    "ai_service_fallback",
                    ai_service_url=ai_url,
                    batch_size=len(jobs),
                    error=str(exc),
                )

        return self._get_embedder().embed_jobs(jobs)

    def _flush_batch(
        self,
        batch: List[Tuple[Any, Dict[str, Any], str]],
        batch_id: str,
    ) -> None:
        if not batch:
            return

        consumer = self._get_consumer()
        storage = self._get_storage()
        jobs = [item[1] for item in batch]

        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                t_emb0 = time.monotonic()
                records = self._embed_jobs(jobs)
                embed_latency_ms = round((time.monotonic() - t_emb0) * 1000, 2)

                t_db0 = time.monotonic()
                storage.save_batch(records)
                db_latency_ms = round((time.monotonic() - t_db0) * 1000, 2)

                total_latency_ms = round((time.monotonic() - t0) * 1000, 2)
                # Commit explicit offsets only after PgVector write succeeds.
                self._commit_records(consumer, [item[0] for item in batch])

                self.metrics["batches_processed"] += 1
                self.metrics["messages_processed"] += len(batch)
                self.metrics["last_batch_latency_ms"] = total_latency_ms

                self._log_event(
                    logging.INFO,
                    "batch_processed",
                    batchId=batch_id,
                    batch_size=len(batch),
                    attempt=attempt + 1,
                    latency_ms=total_latency_ms,
                    embed_latency_ms=embed_latency_ms,
                    db_latency_ms=db_latency_ms,
                )
                return
            except Exception as exc:
                if attempt < self.max_retries:
                    delay = self.base_retry_delay_sec * (2**attempt)
                    self.metrics["retries_total"] += 1
                    self._log_event(
                        logging.WARNING,
                        "batch_retry",
                        batchId=batch_id,
                        batch_size=len(batch),
                        attempt=attempt + 1,
                        max_retries=self.max_retries,
                        backoff_sec=delay,
                        error=str(exc),
                    )
                    self._sleep(delay)
                else:
                    self._log_event(
                        logging.ERROR,
                        "batch_failed_dlq",
                        batchId=batch_id,
                        batch_size=len(batch),
                        attempts=attempt + 1,
                        dlq_topic=self.dlq_topic,
                        error=str(exc),
                    )
                    for record, _job, raw_payload in batch:
                        self._send_to_dlq(
                            record,
                            error=f"Batch processing failed after {self.max_retries} retries: {exc}",
                            raw_payload=raw_payload,
                        )
                    # Commit explicit offsets after DLQ routing so exhausted poison batches do not stall the partition.
                    self._commit_records(consumer, [item[0] for item in batch])
                    return

    def _install_signal_handlers(self) -> Dict[int, Any]:
        previous: Dict[int, Any] = {}
        if threading.current_thread() is not threading.main_thread():
            return previous

        def _handle_signal(signum: int, _frame: Any) -> None:
            self.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        return previous

    def _restore_signal_handlers(self, previous: Dict[int, Any]) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    def _close_resources(self) -> None:
        if self._consumer is not None and hasattr(self._consumer, "close"):
            try:
                self._consumer.close()
            except Exception as exc:
                self._log_event(logging.WARNING, "consumer_close_error", error=str(exc))
        if self._dlq_producer is not None:
            try:
                if hasattr(self._dlq_producer, "flush"):
                    self._dlq_producer.flush()
                if hasattr(self._dlq_producer, "close"):
                    self._dlq_producer.close()
            except Exception as exc:
                self._log_event(logging.WARNING, "dlq_producer_close_error", error=str(exc))

    def run(self) -> Dict[str, Any]:
        """Run the micro-batch Kafka consumer loop until stopped or limits reached."""
        prev_handlers = self._install_signal_handlers()
        consumer = self._get_consumer()
        pending_batch: List[Tuple[Any, Dict[str, Any], str]] = []
        seen_count = 0
        last_activity = time.monotonic()

        self._log_event(
            logging.INFO,
            "consumer_started",
            bootstrap_servers=self.bootstrap_servers,
            topic=self.topic,
            dlq_topic=self.dlq_topic,
            group_id=self.group_id,
            batch_size=self.batch_size,
            max_messages=self.max_messages,
            idle_timeout_sec=self.idle_timeout_sec,
        )

        try:
            while not self._stop_requested:
                records_by_tp = consumer.poll(timeout_ms=self.poll_timeout_ms)
                dlq_routed_in_poll = False

                if records_by_tp:
                    last_activity = time.monotonic()
                    for _tp, records in records_by_tp.items():
                        for record in records:
                            seen_count += 1
                            job_dict, raw_payload, err = self._decode_and_validate(record)
                            if err is not None:
                                self._send_to_dlq(record, error=err, raw_payload=raw_payload)
                                dlq_routed_in_poll = True
                                self._log_event(
                                    logging.WARNING,
                                    "invalid_message_dlq",
                                    topic=getattr(record, "topic", self.topic),
                                    partition=getattr(record, "partition", None),
                                    offset=getattr(record, "offset", None),
                                    dlq_topic=self.dlq_topic,
                                    error=err,
                                )
                            else:
                                assert job_dict is not None
                                pending_batch.append((record, job_dict, raw_payload))
                                if len(pending_batch) >= self.batch_size:
                                    self._flush_batch(pending_batch, batch_id=uuid.uuid4().hex[:12])
                                    pending_batch.clear()
                                    dlq_routed_in_poll = False

                    # Commit explicit offsets for invalid-only polls so poison pills don't block the partition.
                    if dlq_routed_in_poll and not pending_batch:
                        all_polled = [r for recs in records_by_tp.values() for r in recs]
                        self._commit_records(consumer, all_polled)
                else:
                    if pending_batch:
                        self._flush_batch(pending_batch, batch_id=uuid.uuid4().hex[:12])
                        pending_batch.clear()
                        last_activity = time.monotonic()
                    elif (
                        self.idle_timeout_sec is not None
                        and (time.monotonic() - last_activity) >= self.idle_timeout_sec
                    ):
                        self._log_event(
                            logging.INFO,
                            "idle_timeout_reached",
                            idle_timeout_sec=self.idle_timeout_sec,
                        )
                        break

                if self.max_messages is not None and seen_count >= self.max_messages:
                    break

            if pending_batch:
                self._flush_batch(pending_batch, batch_id=uuid.uuid4().hex[:12])
                pending_batch.clear()
        finally:
            self._restore_signal_handlers(prev_handlers)
            self._close_resources()
            self._log_event(logging.INFO, "consumer_stopped", **self.metrics)

        return dict(self.metrics)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Occupify Kafka -> PgVector streaming consumer")
    parser.add_argument("--bootstrap-servers", type=str, default="localhost:9092", help="Kafka broker host:port")
    parser.add_argument("--topic", type=str, default="job-posting-stream", help="Source Kafka topic")
    parser.add_argument("--dlq-topic", type=str, default="job-posting-dlq", help="Dead-letter Kafka topic")
    parser.add_argument("--group-id", type=str, default="occupify-pgvector-indexer", help="Kafka consumer group ID")
    parser.add_argument("--batch-size", type=int, default=32, help="Micro-batch size for embedding & DB upsert")
    parser.add_argument("--max-messages", type=int, default=None, help="Optional max messages to consume before exit")
    parser.add_argument(
        "--idle-timeout-sec",
        type=float,
        default=None,
        help="Optional idle timeout in seconds before clean exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    consumer = JobStreamConsumer(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        dlq_topic=args.dlq_topic,
        group_id=args.group_id,
        batch_size=args.batch_size,
        max_messages=args.max_messages,
        idle_timeout_sec=args.idle_timeout_sec,
        entry_point="cli",
    )
    consumer.run()


if __name__ == "__main__":
    main()
