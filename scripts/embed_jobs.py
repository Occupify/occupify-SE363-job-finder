#!/usr/bin/env python3
"""Batch embed job postings from SQLite or JSON and store into PostgreSQL with pgvector."""

import json
import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.table import Table

from services.embedder import JobEmbedder, DEFAULT_EMBEDDING_MODEL
from services.storage.pgvector_storage import PgVectorStorage
from crawler.storage.sqlite_storage import SQLiteStorage
from crawler.config import DEFAULT_DB_PATH

console = Console()


def load_jobs_from_json(json_path: Path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "jobs" in data:
            return data["jobs"]
        return []


def embed_and_store_jobs(
    sqlite_path: Optional[str] = None,
    json_path: Optional[str] = None,
    batch_size: int = 64,
    limit: Optional[int] = None,
):
    all_jobs = []
    if json_path and Path(json_path).exists():
        console.print(f"[bold cyan]🚀 Loading jobs from JSON:[/bold cyan] {json_path}")
        all_jobs = load_jobs_from_json(Path(json_path))
    else:
        db_path = sqlite_path or str(DEFAULT_DB_PATH)
        if Path(db_path).exists():
            console.print(f"[bold cyan]🚀 Loading jobs from SQLite:[/bold cyan] {db_path}")
            sqlite_storage = SQLiteStorage(db_path)
            all_jobs = sqlite_storage.get_all_jobs(limit=limit)
        else:
            sample_json = PROJECT_ROOT / "data" / "sample_jobs.json"
            if sample_json.exists():
                console.print(f"[bold yellow]SQLite not found, falling back to sample JSON:[/bold yellow] {sample_json}")
                all_jobs = load_jobs_from_json(sample_json)

    if limit and len(all_jobs) > limit:
        all_jobs = all_jobs[:limit]

    total_jobs = len(all_jobs)
    if total_jobs == 0:
        console.print("[bold red]❌ No jobs found to process.[/bold red]")
        return

    console.print(f"[bold green]Found {total_jobs} jobs to process.[/bold green]")
    console.print(f"[bold cyan]Loading embedding model:[/bold cyan] {DEFAULT_EMBEDDING_MODEL}...")

    embedder = JobEmbedder(model_name=DEFAULT_EMBEDDING_MODEL)
    console.print(f"[bold green]Model loaded. Vector dimension:[/bold green] {embedder.dim}")

    console.print("[bold cyan]Connecting to PostgreSQL (pgvector)...[/bold cyan]")
    pg_storage = PgVectorStorage(dim=embedder.dim)

    # Process in batches with progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Embedding & Storing in PostgreSQL...", total=total_jobs)

        for i in range(0, total_jobs, batch_size):
            chunk = all_jobs[i : i + batch_size]
            embedded_records = embedder.embed_jobs(chunk, batch_size=batch_size)
            pg_storage.save_batch(embedded_records)
            progress.advance(task, len(chunk))

    # Display final statistics
    table = Table(title="✨ PostgreSQL & pgvector Sync Summary", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Total Processed", str(total_jobs))
    table.add_row("Total in PostgreSQL", str(pg_storage.count()))
    table.add_row("Total with Embeddings", str(pg_storage.count_embedded()))
    table.add_row("Vector Dimension", str(embedder.dim))
    table.add_row("Model Name", embedder.model_name)
    console.print("\n", table)


if __name__ == "__main__":
    import argparse
    from typing import Optional

    parser = argparse.ArgumentParser(description="Embed jobs and store in PostgreSQL with pgvector")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for embedding and DB upsert")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of jobs to process (for testing)")
    parser.add_argument("--db-path", type=str, default=None, help="Path to SQLite jobs.db")
    parser.add_argument("--json-path", type=str, default=None, help="Path to sample_jobs.json")

    args = parser.parse_args()
    embed_and_store_jobs(
        sqlite_path=args.db_path,
        json_path=args.json_path,
        batch_size=args.batch_size,
        limit=args.limit,
    )
