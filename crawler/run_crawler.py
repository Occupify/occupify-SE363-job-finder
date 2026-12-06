#!/usr/bin/env python3
"""Crawler entry point for multi-platform tech recruitment portals.

Stores directly into PostgreSQL with pgvector (zero intermediate SQLite data lake required).
"""

import sys
import os
import signal
import threading
import time
import uuid
import argparse
import logging
from pathlib import Path
from typing import Optional, Any

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from crawler.config import (
    PG_HOST,
    PG_PORT,
    PG_DB,
    PG_USER,
    PG_PASSWORD,
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    DEFAULT_DELAY_MIN,
    DEFAULT_DELAY_MAX,
    DEFAULT_DB_PATH,
    DEFAULT_MAX_SAFETY_PAGES,
    CRAWLER_MAX_PAGES_PER_PLATFORM,
    EXPIRED_RETENTION_DAYS,
    CRAWLER_SCHEDULE_TIME,
    CRAWLER_DISABLED_PLATFORMS,
)
from crawler.crawlers import (
    BaseCrawler,
    VietnamWorksCrawler,
    TopDevCrawler,
    CareerVietCrawler,
    GlintsCrawler,
    CareerLinkCrawler,
    YboxCrawler,
    Job3sCrawler,
    JobokoCrawler,
    DevworkCrawler,
    AnidayCrawler,
)
from crawler.storage.state_manager import StateManager
from crawler.storage.redis_dedup import RedisDeduplicator
from crawler.storage.exporter import DataExporter

console = Console()
logger = logging.getLogger(__name__)


def setup_logger(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def show_stats(db_storage: Any, redis_dedup: Optional[RedisDeduplicator] = None):
    counts = db_storage.count_by_source()
    table = Table(title="📊 Job Database Summary (By Source)", header_style="bold magenta")
    table.add_column("Source", style="cyan")
    table.add_column("Total Postings", justify="right", style="green")

    total = 0
    for src, cnt in counts.items():
        table.add_row(src, str(cnt))
        total += cnt
    table.add_section()
    table.add_row("[bold]TOTAL[/bold]", f"[bold]{total}[/bold]")
    console.print(table)

    # Roles summary
    role_counts = db_storage.count_by_role()
    if role_counts:
        rtable = Table(title="🎯 Postings by Role Taxonomy", header_style="bold yellow")
        rtable.add_column("Role Domain", style="cyan")
        rtable.add_column("Total Postings", justify="right", style="green")
        for r_name, r_cnt in role_counts.items():
            rtable.add_row(r_name, str(r_cnt))
        console.print(rtable)

    # Levels summary
    if hasattr(db_storage, "count_by_level"):
        level_counts = db_storage.count_by_level()
        if level_counts:
            ltable = Table(title="🎓 Postings by Canonical Level", header_style="bold green")
            ltable.add_column("Level", style="cyan")
            ltable.add_column("Total Postings", justify="right", style="green")
            for l_name, l_cnt in level_counts.items():
                ltable.add_row(l_name, str(l_cnt))
            console.print(ltable)

    if hasattr(db_storage, "count_embedded"):
        embedded_count = db_storage.count_embedded()
        console.print(f"[bold green]✨ Dense Embeddings in Database:[/bold green] {embedded_count} / {db_storage.count()}")

    if redis_dedup and redis_dedup.is_connected:
        console.print(f"[bold cyan]⚡ Redis Dedup Cache:[/bold cyan] {redis_dedup.count()} tracked job IDs\n")


def rebuild_market_graph_from_args(args) -> bool:
    """Rebuild vn_market_graph.json from the current crawled jobs database."""
    from ml_training.graph.build_vn_market_graph import build_vn_market_graph

    source = "sqlite" if getattr(args, "sqlite", None) else "postgres"
    console.print(f"[bold cyan]🔄 Rebuilding VN Market GNN Graph from {source}...[/bold cyan]")
    try:
        payload = build_vn_market_graph(
            source=source,
            sqlite_path=getattr(args, "sqlite", None),
            pg_config={
                "host": args.pg_host,
                "port": args.pg_port,
                "dbname": args.pg_db,
                "user": args.pg_user,
                "password": args.pg_password,
            },
            active_only=not getattr(args, "include_closed", False),
        )
        console.print(
            f"[bold green]✓ Market graph updated:[/bold green] "
            f"{len(payload.get('nodes', []))} nodes, {len(payload.get('edges', []))} edges "
            "(API will auto-reload on next request)."
        )
        return True
    except Exception as e:
        console.print(f"[bold red]❌ Failed to rebuild market graph: {e}[/bold red]")
        logger.exception("Market graph rebuild failed")
        return False


def handle_crawl(args, stop_event: Optional[threading.Event] = None):
    setup_logger(args.verbose)
    run_id = uuid.uuid4().hex[:12]
    entry_point = "scheduler" if stop_event is not None else "cli"
    cycle_start = time.time()
    logger.info(
        "event=crawl_cycle_started run_id=%s entry_point=%s source=%s max_age_days=%s close_within_days=%s",
        run_id,
        entry_point,
        args.source,
        args.max_age_days,
        getattr(args, "close_within_days", None),
    )

    # 1. Initialize Primary Database Storage (PostgreSQL + pgvector by default)
    if args.sqlite:
        from crawler.storage.sqlite_storage import SQLiteStorage
        console.print(f"[bold yellow]Using SQLite fallback storage:[/bold yellow] {args.sqlite}")
        db_storage = SQLiteStorage(args.sqlite)
        embedder = None
    else:
        # 1. Initialize Embedder first so PgVectorStorage matches embedder.dim
        embedder = None
        if not args.no_embed:
            from services.embedder import JobEmbedder
            console.print("[bold cyan]Loading SentenceTransformer embedding model for on-the-fly vectorization...[/bold cyan]")
            embedder = JobEmbedder()
            console.print(f"[bold green]✓ Embedder ready. Vector dimension:[/bold green] {embedder.dim}")

        from services.storage.pgvector_storage import PgVectorStorage
        console.print(f"[bold cyan]🚀 Connecting directly to PostgreSQL vector database ({args.pg_host}:{args.pg_port}/{args.pg_db})...[/bold cyan]")
        try:
            db_storage = PgVectorStorage(
                host=args.pg_host,
                port=args.pg_port,
                dbname=args.pg_db,
                user=args.pg_user,
                password=args.pg_password,
                dim=embedder.dim if embedder else 1024,
            )
            console.print(f"[bold green]✓ Connected to PostgreSQL. Current stored jobs: {db_storage.count()}[/bold green]")
        except Exception as e:
            console.print(f"[bold red]❌ Failed to connect to PostgreSQL: {e}[/bold red]")
            console.print("[yellow]Hint: Ensure your PostgreSQL container is running (e.g. 'podman start occupify-pgvector')[/yellow]")
            if stop_event is not None:
                raise RuntimeError(f"Failed to connect to PostgreSQL: {e}") from e
            sys.exit(1)

        # Pre-crawl expired-job maintenance sweep and retention pruning
        retention_days = getattr(args, "expired_retention_days", EXPIRED_RETENTION_DAYS)
        try:
            marked = db_storage.mark_expired_jobs() if hasattr(db_storage, "mark_expired_jobs") else 0
            pruned = (
                db_storage.prune_expired_jobs(older_than_days=retention_days)
                if hasattr(db_storage, "prune_expired_jobs")
                else 0
            )
            logger.info(
                "event=expired_maintenance_completed run_id=%s entry_point=%s marked_expired=%d pruned_expired=%d retention_days=%d",
                run_id,
                entry_point,
                marked,
                pruned,
                retention_days,
            )
            console.print(
                f"[bold cyan]🧹 Expired-job maintenance:[/bold cyan] marked={marked} expired, pruned={pruned} (>{retention_days}d)"
            )
        except Exception as maint_err:
            logger.warning(
                "event=expired_maintenance_failed run_id=%s entry_point=%s error=%s",
                run_id,
                entry_point,
                maint_err,
            )
            console.print(
                f"[yellow]⚠️ Warning: Expired-job maintenance failed ({maint_err}). Continuing crawl.[/yellow]"
            )

    state_manager = StateManager()

    # Optional Kafka producer
    kafka_producer = None
    if getattr(args, "kafka", False):
        try:
            import json
            from kafka import KafkaProducer

            kafka_producer = KafkaProducer(
                bootstrap_servers=args.kafka_bootstrap,
                value_serializer=lambda v: json.dumps(v, ensure_ascii=False, default=str).encode("utf-8"),
                key_serializer=lambda k: str(k).encode("utf-8") if k else None,
            )
            console.print(f"[bold green]✓ Kafka producer connected ({args.kafka_bootstrap}) -> topic 'job-posting-stream'[/bold green]")
        except Exception as e:
            logging.getLogger(__name__).warning(
                f"Kafka unreachable ({args.kafka_bootstrap}): {e}. Continuing without Kafka streaming."
            )
            console.print(f"[yellow]⚠️ Warning: Kafka unreachable ({e}). Continuing without Kafka streaming.[/yellow]")
            kafka_producer = None

    # 3. Initialize Redis Deduplicator & sync from database
    redis_dedup = RedisDeduplicator(
        host=args.redis_host,
        port=args.redis_port,
        db=args.redis_db,
    )
    if redis_dedup.is_connected:
        redis_dedup.sync_from_storage(db_storage)
    else:
        console.print("[yellow]⚠️ Warning: Redis unreachable. Proceeding with database unique constraints.[/yellow]")

    sources_map = {
        "vietnamworks": VietnamWorksCrawler,
        "careerviet": CareerVietCrawler,
        "glints": GlintsCrawler,
        "ybox": YboxCrawler,
        "joboko": JobokoCrawler,
        "devwork": DevworkCrawler,
        "aniday": AnidayCrawler,
        "careerlink": CareerLinkCrawler,
        "job3s": Job3sCrawler,
        "topdev": TopDevCrawler,
    }

    if args.source == "all":
        disabled = CRAWLER_DISABLED_PLATFORMS
        targets = [p for p in sources_map.keys() if p not in disabled]
        skipped = [p for p in sources_map.keys() if p in disabled]
        if skipped:
            console.print(f"[yellow]Skipping disabled platforms (CRAWLER_DISABLED_PLATFORMS):[/yellow] {', '.join(skipped)}")
    else:
        if args.source not in sources_map:
            console.print(f"[bold red]Unknown source:[/bold red] {args.source}")
            return
        targets = [args.source]

    console.print(f"[bold green]Target platforms:[/bold green] {', '.join(targets)}")
    if args.role:
        console.print(f"[bold cyan]Role taxonomy filter:[/bold cyan] {args.role}")

    total_new = 0
    stop_requested = False

    def _should_stop() -> bool:
        return stop_requested or (stop_event is not None and stop_event.is_set())

    def sigint_handler(sig, frame):
        nonlocal stop_requested
        stop_requested = True

    installed_sigint = False
    prev_sigint_handler = None
    if stop_event is None and threading.current_thread() is threading.main_thread():
        prev_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, sigint_handler)
        installed_sigint = True

    try:
        for src_name in targets:
            if _should_stop():
                break
            platform_start = time.time()
            crawler_cls = sources_map[src_name]
            crawler = crawler_cls(
                delay_min=args.delay_min,
                delay_max=args.delay_max,
                redis_dedup=redis_dedup,
            )

            default_start = 0 if src_name == "vietnamworks" else 1
            start_page = state_manager.get_resume_page(src_name, default=default_start) if args.resume else default_start
            existing_ids = db_storage.get_existing_ids(source=src_name) if args.skip_existing else set()

            logger.info(
                "event=platform_crawl_started run_id=%s entry_point=%s platform=%s start_page=%d existing_count=%d",
                run_id,
                entry_point,
                src_name,
                start_page,
                len(existing_ids),
            )
            console.print(f"\n[bold blue]=== Crawling {src_name.upper()} (Start: Page {start_page}, In DB: {len(existing_ids)}) ===[/bold blue]")

            effective_limit = args.limit if (args.limit and args.limit > 0) else None
            count = 0
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("Jobs: [bold green]{task.completed}[/bold green]"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"[cyan]Streaming from {src_name}...", total=effective_limit)

                def make_page_callback(sname):
                    def on_page(page_num):
                        state_manager.save_checkpoint(sname, page_num, crawled_count=0, status="running")
                        if page_num == 1 or page_num % 5 == 0:
                            logger.info(
                                "event=platform_crawl_progress run_id=%s entry_point=%s platform=%s page=%d new_jobs=%d",
                                run_id,
                                entry_point,
                                sname,
                                page_num,
                                count,
                            )
                    return on_page

                effective_max_pages = (
                    args.max_pages
                    if getattr(args, "max_pages", None) is not None
                    else CRAWLER_MAX_PAGES_PER_PLATFORM
                )

                crawl_kwargs = {
                    "limit": effective_limit,
                    "max_pages": effective_max_pages,
                    "start_page": start_page,
                    "existing_ids": existing_ids,
                    "on_page_start": make_page_callback(src_name),
                    "max_age_days": args.max_age_days,
                    "close_within_days": getattr(args, "close_within_days", None),
                    "max_safety_pages": getattr(args, "max_safety_pages", DEFAULT_MAX_SAFETY_PAGES),
                }

                batch_buffer = []
                batch_size = 32

                def _flush_crawl_batch():
                    if not batch_buffer:
                        return
                    if args.sqlite:
                        for item in batch_buffer:
                            db_storage.save_job(item)
                    else:
                        db_storage.save_jobs(batch_buffer, embed=(embedder is not None), embedder=embedder)
                    if kafka_producer is not None:
                        for item in batch_buffer:
                            try:
                                fut = kafka_producer.send("job-posting-stream", key=item.id, value=item.to_flat_dict())
                                if hasattr(fut, "get"):
                                    fut.get(timeout=10)
                            except Exception as ke:
                                logger.warning(f"Failed to emit job {item.id} to Kafka: {ke}")
                    batch_buffer.clear()

                try:
                    for job in crawler.crawl(**crawl_kwargs):
                        if _should_stop():
                            break
                        # Dedicated inline text logging per crawler
                        crawler.log_success(job, elapsed_ms=getattr(crawler, "last_latency_ms", 0.0))
                        batch_buffer.append(job)
                        if len(batch_buffer) >= batch_size:
                            _flush_crawl_batch()
                        count += 1
                        total_new += 1
                        progress.advance(task, 1)
                        if count % 25 == 0:
                            logger.info(
                                "event=platform_crawl_progress run_id=%s entry_point=%s platform=%s page=%d new_jobs=%d",
                                run_id,
                                entry_point,
                                src_name,
                                getattr(crawler, "current_page", start_page),
                                count,
                            )

                        if effective_limit and count >= effective_limit:
                            break
                    _flush_crawl_batch()
                except Exception as e:
                    try:
                        _flush_crawl_batch()
                    except Exception as flush_exc:
                        logger.warning(
                            "event=platform_flush_failed run_id=%s entry_point=%s platform=%s error=%s",
                            run_id,
                            entry_point,
                            src_name,
                            flush_exc,
                        )
                        batch_buffer.clear()
                    platform_ms = int((time.time() - platform_start) * 1000)
                    logger.error(
                        "event=platform_crawl_failed run_id=%s entry_point=%s platform=%s new_jobs=%d duration_ms=%d error=%s",
                        run_id,
                        entry_point,
                        src_name,
                        count,
                        platform_ms,
                        e,
                        exc_info=True,
                    )
                    console.print(f"[bold red]❌ Error during {src_name} crawl: {e}[/bold red]")
                    state_manager.save_checkpoint(src_name, getattr(crawler, "current_page", start_page), crawled_count=count, status="failed")
                    continue

            if _should_stop():
                logger.info(
                    "event=crawl_cycle_interrupted run_id=%s entry_point=%s platform=%s new_jobs=%d",
                    run_id,
                    entry_point,
                    src_name,
                    total_new,
                )
                console.print("\n[bold yellow]⚠️ Crawl interrupted! Saved progress cleanly.[/bold yellow]")
                break

            state_manager.mark_completed(src_name)
            platform_ms = int((time.time() - platform_start) * 1000)
            logger.info(
                "event=platform_crawl_completed run_id=%s entry_point=%s platform=%s new_jobs=%d duration_ms=%d",
                run_id,
                entry_point,
                src_name,
                count,
                platform_ms,
            )
            console.print(f"[green]✓ Completed {src_name}:[/green] {count} new active jobs processed directly into database.")
    finally:
        if installed_sigint:
            signal.signal(signal.SIGINT, prev_sigint_handler)

    state_manager.save()
    if kafka_producer is not None:
        try:
            kafka_producer.flush()
            kafka_producer.close()
        except Exception as ke:
            logger.warning(f"Error closing Kafka producer: {ke}")

    total_ms = int((time.time() - cycle_start) * 1000)
    logger.info(
        "event=crawl_cycle_completed run_id=%s entry_point=%s total_new=%d duration_ms=%d",
        run_id,
        entry_point,
        total_new,
        total_ms,
    )
    console.print(f"\n[bold green]🎉 Crawl finished! Total new jobs processed into database: {total_new}[/bold green]\n")
    show_stats(db_storage, redis_dedup)

    # Rebuild VN Market GNN Graph after each crawl batch so /api/v1/market-graph reflects new jobs
    skip_graph_rebuild = getattr(args, "skip_graph_rebuild", False)
    force_graph_rebuild = getattr(args, "force_graph_rebuild", False)
    if not skip_graph_rebuild and (total_new > 0 or force_graph_rebuild):
        rebuild_market_graph_from_args(args)
    elif skip_graph_rebuild:
        console.print("[dim]Skipped market graph rebuild (--skip-graph-rebuild).[/dim]")
    else:
        console.print("[dim]No new jobs crawled; keeping existing market graph artifact.[/dim]")

    # Strategy comparison leaderboard
    try:
        from crawler.storage.crawler_metrics import CrawlerMetricsCollector
        CrawlerMetricsCollector().print_leaderboard()
    except Exception as e:
        logger.warning(f"Failed to display metrics leaderboard: {e}")


def handle_rebuild_graph(args):
    setup_logger(args.verbose)
    ok = rebuild_market_graph_from_args(args)
    if not ok:
        sys.exit(1)


def handle_stats(args):
    setup_logger(args.verbose)
    if args.sqlite:
        from crawler.storage.sqlite_storage import SQLiteStorage
        db_storage = SQLiteStorage(args.sqlite)
    else:
        from services.storage.pgvector_storage import PgVectorStorage
        db_storage = PgVectorStorage(
            host=args.pg_host,
            port=args.pg_port,
            dbname=args.pg_db,
            user=args.pg_user,
            password=args.pg_password,
        )

    redis_dedup = RedisDeduplicator(
        host=args.redis_host,
        port=args.redis_port,
        db=args.redis_db,
    )
    show_stats(db_storage, redis_dedup)


def handle_export(args):
    setup_logger(args.verbose)
    from services.storage.pgvector_storage import PgVectorStorage
    db_storage = PgVectorStorage(
        host=args.pg_host,
        port=args.pg_port,
        dbname=args.pg_db,
        user=args.pg_user,
        password=args.pg_password,
    )
    page_size = 500
    offset = 0
    exported = 0
    if args.format == "csv":
        import csv
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = None
            while True:
                batch = db_storage.get_all_jobs(limit=page_size, offset=offset)
                if not batch:
                    break
                for j in batch:
                    j.pop("embedding", None)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(batch[0].keys()))
                    writer.writeheader()
                writer.writerows(batch)
                exported += len(batch)
                offset += page_size
        console.print(f"[bold green]Exported {exported} jobs to CSV:[/bold green] {args.output}")
    elif args.format == "jsonl":
        import json
        with open(args.output, "w", encoding="utf-8") as f:
            while True:
                batch = db_storage.get_all_jobs(limit=page_size, offset=offset)
                if not batch:
                    break
                for j in batch:
                    j.pop("embedding", None)
                    f.write(json.dumps(j, ensure_ascii=False, default=str) + "\n")
                exported += len(batch)
                offset += page_size
        console.print(f"[bold green]Exported {exported} jobs to JSONL:[/bold green] {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Occupify - Direct Database Multi-Platform Tech Job Crawler")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: crawl
    crawl_parser = subparsers.add_parser("crawl", help="Start crawling jobs directly into database")
    crawl_parser.add_argument(
        "--source",
        type=str,
        default="all",
        choices=[
            "all",
            "vietnamworks",
            "topdev",
            "careerviet",
            "glints",
            "careerlink",
            "ybox",
            "job3s",
            "joboko",
            "devwork",
            "aniday",
        ],
        help="Platform to crawl",
    )
    crawl_parser.add_argument("--role", type=str, default=None, help="Filter by role category (e.g. software, ai, data, devops_cloud, project)")
    crawl_parser.add_argument("--limit", type=int, default=None, help="Max jobs to crawl per platform (default: None, crawl all jobs)")
    crawl_parser.add_argument("--max-pages", type=int, default=None, help="Max pages per platform")
    crawl_parser.add_argument("--max-safety-pages", type=int, default=DEFAULT_MAX_SAFETY_PAGES, help=f"Hard safety ceiling on pages per platform (default: {DEFAULT_MAX_SAFETY_PAGES})")
    crawl_parser.add_argument("--max-age-days", type=int, default=30, help="Drop jobs older than this number of days (default: 30)")
    crawl_parser.add_argument("--close-within-days", type=int, default=None, help="Optional: only keep jobs closing within N days; omit to keep all active jobs up to max-age-days")
    crawl_parser.add_argument("--expired-retention-days", type=int, default=EXPIRED_RETENTION_DAYS, help=f"Prune expired jobs older than N days (default: {EXPIRED_RETENTION_DAYS})")
    crawl_parser.add_argument("--kafka", action="store_true", default=False, help="Emit crawled jobs to Kafka topic job-posting-stream")
    crawl_parser.add_argument("--kafka-bootstrap", type=str, default="localhost:9092", help="Kafka bootstrap servers")
    crawl_parser.add_argument("--delay-min", type=float, default=DEFAULT_DELAY_MIN, help="Minimum request delay in seconds")
    crawl_parser.add_argument("--delay-max", type=float, default=DEFAULT_DELAY_MAX, help="Maximum request delay in seconds")
    crawl_parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip already stored IDs")
    crawl_parser.add_argument("--resume", action="store_true", default=False, help="Resume from last saved checkpoint")
    crawl_parser.add_argument("--no-embed", action="store_true", default=False, help="Disable on-the-fly vector embedding during crawl")
    crawl_parser.add_argument("--skip-graph-rebuild", action="store_true", default=False, help="Skip rebuilding vn_market_graph.json after crawl completes")
    crawl_parser.add_argument("--force-graph-rebuild", action="store_true", default=False, help="Rebuild vn_market_graph.json even if 0 new jobs were crawled")
    crawl_parser.add_argument("--sqlite", type=str, default=None, help="Optional SQLite path if fallback is desired")

    # DB Connection params
    crawl_parser.add_argument("--pg-host", type=str, default=PG_HOST, help="PostgreSQL host")
    crawl_parser.add_argument("--pg-port", type=int, default=PG_PORT, help="PostgreSQL port")
    crawl_parser.add_argument("--pg-db", type=str, default=PG_DB, help="PostgreSQL database name")
    crawl_parser.add_argument("--pg-user", type=str, default=PG_USER, help="PostgreSQL user")
    crawl_parser.add_argument("--pg-password", type=str, default=PG_PASSWORD, help="PostgreSQL password")

    # Redis params
    crawl_parser.add_argument("--redis-host", type=str, default=REDIS_HOST, help="Redis host")
    crawl_parser.add_argument("--redis-port", type=int, default=REDIS_PORT, help="Redis port")
    crawl_parser.add_argument("--redis-db", type=int, default=REDIS_DB, help="Redis DB index")
    crawl_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    # Subcommand: metrics
    metrics_parser = subparsers.add_parser("metrics", help="Show crawling strategy performance leaderboard across all 10 Vietnam platforms")
    metrics_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    # Subcommand: stats
    stats_parser = subparsers.add_parser("stats", help="Show database and redis stats")
    stats_parser.add_argument("--sqlite", type=str, default=None, help="Optional SQLite path")
    stats_parser.add_argument("--pg-host", type=str, default=PG_HOST, help="PostgreSQL host")
    stats_parser.add_argument("--pg-port", type=int, default=PG_PORT, help="PostgreSQL port")
    stats_parser.add_argument("--pg-db", type=str, default=PG_DB, help="PostgreSQL database name")
    stats_parser.add_argument("--pg-user", type=str, default=PG_USER, help="PostgreSQL user")
    stats_parser.add_argument("--pg-password", type=str, default=PG_PASSWORD, help="PostgreSQL password")
    stats_parser.add_argument("--redis-host", type=str, default=REDIS_HOST, help="Redis host")
    stats_parser.add_argument("--redis-port", type=int, default=REDIS_PORT, help="Redis port")
    stats_parser.add_argument("--redis-db", type=int, default=REDIS_DB, help="Redis DB index")
    stats_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    # Subcommand: export
    export_parser = subparsers.add_parser("export", help="Export jobs from PostgreSQL")
    export_parser.add_argument("--format", type=str, choices=["csv", "jsonl"], default="jsonl", help="Output format")
    export_parser.add_argument("--output", type=str, required=True, help="Output file path")
    export_parser.add_argument("--pg-host", type=str, default=PG_HOST, help="PostgreSQL host")
    export_parser.add_argument("--pg-port", type=int, default=PG_PORT, help="PostgreSQL port")
    export_parser.add_argument("--pg-db", type=str, default=PG_DB, help="PostgreSQL database name")
    export_parser.add_argument("--pg-user", type=str, default=PG_USER, help="PostgreSQL user")
    export_parser.add_argument("--pg-password", type=str, default=PG_PASSWORD, help="PostgreSQL password")
    export_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    # Subcommand: rebuild-graph
    graph_parser = subparsers.add_parser("rebuild-graph", help="Rebuild VN Market GNN Graph JSON from the jobs database")
    graph_parser.add_argument("--sqlite", type=str, default=None, help="Optional SQLite path instead of PostgreSQL")
    graph_parser.add_argument("--include-closed", action="store_true", default=False, help="Include closed jobs when rebuilding graph")
    graph_parser.add_argument("--pg-host", type=str, default=PG_HOST, help="PostgreSQL host")
    graph_parser.add_argument("--pg-port", type=int, default=PG_PORT, help="PostgreSQL port")
    graph_parser.add_argument("--pg-db", type=str, default=PG_DB, help="PostgreSQL database name")
    graph_parser.add_argument("--pg-user", type=str, default=PG_USER, help="PostgreSQL user")
    graph_parser.add_argument("--pg-password", type=str, default=PG_PASSWORD, help="PostgreSQL password")
    graph_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    # Subcommand: schedule (daily automated crawl)
    sched_parser = subparsers.add_parser("schedule", help="Run automated daily crawler on a schedule")
    sched_parser.add_argument("--time", type=str, default=CRAWLER_SCHEDULE_TIME, help=f"Daily execution time in 24h HH:MM (default: {CRAWLER_SCHEDULE_TIME})")
    sched_parser.add_argument("--interval-hours", type=float, default=None, help="Alternative fixed interval in hours (e.g. 24)")
    sched_parser.add_argument("--run-now", action="store_true", default=False, help="Execute an immediate crawl on start before scheduled wait")
    sched_parser.add_argument("--source", type=str, default="all", help="Platform to crawl")
    sched_parser.add_argument("--role", type=str, default=None, help="Filter by role category")
    sched_parser.add_argument("--limit", type=int, default=None, help="Max jobs to crawl per platform (default: None, crawl all jobs)")
    sched_parser.add_argument("--max-pages", type=int, default=None, help="Max pages per platform")
    sched_parser.add_argument("--max-safety-pages", type=int, default=DEFAULT_MAX_SAFETY_PAGES, help=f"Hard safety ceiling on pages per platform (default: {DEFAULT_MAX_SAFETY_PAGES})")
    sched_parser.add_argument("--max-age-days", type=int, default=30, help="Drop jobs older than this number of days (default: 30)")
    sched_parser.add_argument("--close-within-days", type=int, default=None, help="Optional: only keep jobs closing within N days; omit to keep all active jobs up to max-age-days")
    sched_parser.add_argument("--expired-retention-days", type=int, default=EXPIRED_RETENTION_DAYS, help=f"Prune expired jobs older than N days (default: {EXPIRED_RETENTION_DAYS})")
    sched_parser.add_argument("--kafka", action="store_true", default=False, help="Emit crawled jobs to Kafka topic")
    sched_parser.add_argument("--kafka-bootstrap", type=str, default="localhost:9092", help="Kafka bootstrap servers")
    sched_parser.add_argument("--delay-min", type=float, default=DEFAULT_DELAY_MIN, help="Minimum request delay")
    sched_parser.add_argument("--delay-max", type=float, default=DEFAULT_DELAY_MAX, help="Maximum request delay")
    sched_parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip already stored IDs")
    sched_parser.add_argument("--resume", action="store_true", default=False, help="Resume from last checkpoint")
    sched_parser.add_argument("--no-embed", action="store_true", default=False, help="Disable vector embedding")
    sched_parser.add_argument("--skip-graph-rebuild", action="store_true", default=False, help="Skip rebuilding vn_market_graph.json after scheduled crawl")
    sched_parser.add_argument("--force-graph-rebuild", action="store_true", default=False, help="Rebuild vn_market_graph.json even if 0 new jobs were crawled")
    sched_parser.add_argument("--sqlite", type=str, default=None, help="Optional SQLite path")
    sched_parser.add_argument("--pg-host", type=str, default=PG_HOST, help="PostgreSQL host")
    sched_parser.add_argument("--pg-port", type=int, default=PG_PORT, help="PostgreSQL port")
    sched_parser.add_argument("--pg-db", type=str, default=PG_DB, help="PostgreSQL database name")
    sched_parser.add_argument("--pg-user", type=str, default=PG_USER, help="PostgreSQL user")
    sched_parser.add_argument("--pg-password", type=str, default=PG_PASSWORD, help="PostgreSQL password")
    sched_parser.add_argument("--redis-host", type=str, default=REDIS_HOST, help="Redis host")
    sched_parser.add_argument("--redis-port", type=int, default=REDIS_PORT, help="Redis port")
    sched_parser.add_argument("--redis-db", type=int, default=REDIS_DB, help="Redis DB index")
    sched_parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    args = parser.parse_args()
    if args.command == "crawl":
        handle_crawl(args)
    elif args.command == "schedule":
        setup_logger(args.verbose)
        from crawler.scheduler import DailyCrawlerScheduler

        scheduler = DailyCrawlerScheduler(
            crawl_fn=lambda: None,
            run_time=args.time,
            interval_hours=args.interval_hours,
            run_now=args.run_now,
        )

        def _job():
            handle_crawl(args, stop_event=scheduler.stop_event)

        scheduler.crawl_fn = _job
        console.print("[bold cyan]🗓️  Occupify Daily Crawler Scheduler started.[/bold cyan]")
        if args.interval_hours:
            console.print(f"Interval mode: every [bold green]{args.interval_hours}[/bold green] hours")
        else:
            console.print(f"Daily mode: runs at [bold green]{args.time}[/bold green] every morning")
        scheduler.start()
    elif args.command == "metrics":
        from crawler.storage.crawler_metrics import CrawlerMetricsCollector
        CrawlerMetricsCollector().print_leaderboard()
    elif args.command == "stats":
        handle_stats(args)
    elif args.command == "export":
        handle_export(args)
    elif args.command == "rebuild-graph":
        handle_rebuild_graph(args)


if __name__ == "__main__":
    main()
