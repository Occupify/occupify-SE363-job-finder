#!/usr/bin/env python3
"""Kafka Producer: Publishes real or simulated job postings into Kafka topic 'job-posting-stream'."""

import json
import time
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from producer.mock_generator import get_sample_jobs, generate_mock_job

console = Console()


def create_kafka_producer(bootstrap_servers: str):
    try:
        from kafka import KafkaProducer
        return KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v, ensure_ascii=False, default=str).encode("utf-8"),
            key_serializer=lambda k: str(k).encode("utf-8") if k else None,
        )
    except Exception as e:
        console.print(f"[bold yellow]⚠️ Kafka broker connection failed ({e}). Running in Dry-Run demo mode.[/bold yellow]")
        return None


def _sanitize_postgres_job(row: Dict[str, Any]) -> Dict[str, Any]:
    """Strip vector columns and convert datetime objects for Kafka JSON serialization."""
    item = dict(row)
    item.pop("embedding", None)
    if item.get("embedded_at") is not None and hasattr(item["embedded_at"], "isoformat"):
        item["embedded_at"] = item["embedded_at"].isoformat()
    return item


def produce_jobs(
    bootstrap_servers: str = "localhost:9092",
    topic: str = "job-posting-stream",
    source: str = "sample",
    interval: float = 1.0,
    limit: int = 30,
):
    producer = create_kafka_producer(bootstrap_servers)

    try:
        jobs: List[Dict[str, Any]] = []
        if source == "sample":
            jobs = get_sample_jobs()
            if not jobs:
                console.print("[yellow]Sample jobs not found, generating mock jobs...[/yellow]")
                jobs = [generate_mock_job(i) for i in range(1, limit + 1)]
        elif source == "mock":
            jobs = [generate_mock_job(i) for i in range(1, limit + 1)]
        elif source == "sqlite":
            from crawler.storage.sqlite_storage import SQLiteStorage
            from crawler.config import DEFAULT_DB_PATH
            if Path(DEFAULT_DB_PATH).exists():
                storage = SQLiteStorage(str(DEFAULT_DB_PATH))
                jobs = [
                    j.to_flat_dict() if hasattr(j, "to_flat_dict") else dict(j)
                    for j in storage.get_all_jobs(limit=limit)
                ]
            else:
                console.print(f"[red]SQLite file {DEFAULT_DB_PATH} not found. Falling back to sample.[/red]")
                jobs = get_sample_jobs()
        elif source == "postgres":
            from services.storage.pgvector_storage import PgVectorStorage
            storage = PgVectorStorage()
            jobs = [_sanitize_postgres_job(row) for row in storage.get_all_jobs(limit=limit)]

        if limit and len(jobs) > limit:
            jobs = jobs[:limit]

        console.print(f"[bold green]🚀 Commencing stream to Kafka topic:[/bold green] [bold cyan]{topic}[/bold cyan] ({len(jobs)} jobs)")

        for idx, job in enumerate(jobs, start=1):
            job_id = job.get("id") or f"job:{idx}"
            title = job.get("title", "Untitled")

            if producer:
                future = producer.send(topic, key=job_id, value=job)
                if hasattr(future, "get"):
                    future.get(timeout=10)
                producer.flush()
                console.print(f"[green]✓ Produced #{idx}:[/green] [bold white]{title}[/bold white] (ID: {job_id})")
            else:
                console.print(f"[dim][Dry-Run][/dim] #{idx} [bold white]{title}[/bold white] (ID: {job_id})")

            if idx < len(jobs):
                time.sleep(interval)

        console.print(f"\n[bold green]🎉 Done. Produced {len(jobs)} job postings to '{topic}'.[/bold green]")
    finally:
        if producer is not None:
            if hasattr(producer, "flush"):
                producer.flush()
            if hasattr(producer, "close"):
                producer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream job postings to Kafka")
    parser.add_argument("--kafka-bootstrap", type=str, default="localhost:9092", help="Kafka broker host:port")
    parser.add_argument("--topic", type=str, default="job-posting-stream", help="Kafka topic name")
    parser.add_argument(
        "--source",
        type=str,
        choices=["sample", "mock", "sqlite", "postgres"],
        default="sample",
        help="Data source",
    )
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds delay between messages")
    parser.add_argument("--limit", type=int, default=20, help="Max jobs to stream")

    args = parser.parse_args()
    produce_jobs(
        bootstrap_servers=args.kafka_bootstrap,
        topic=args.topic,
        source=args.source,
        interval=args.interval,
        limit=args.limit,
    )
