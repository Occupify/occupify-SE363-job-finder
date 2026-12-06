#!/usr/bin/env python3
"""Crawler entry point for multi-platform tech recruitment portals.

Stores directly into PostgreSQL with pgvector (zero intermediate SQLite data lake required).
"""

import sys
import os
import signal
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
)
from crawler.crawlers import (
    BaseCrawler,
    VietnamWorksCrawler,
    ITviecCrawler,
    CareerLinkCrawler,
    TimViec365Crawler,
    IndeedCrawler,
    TopCVCrawler,
    TopDevCrawler,
    GlintsCrawler,
    CareerVietCrawler,
    JobsGOCrawler,
    Vieclam24hCrawler,
    OneTwoThreeJobCrawler,
    YboxCrawler,
)
from crawler.storage.state_manager import StateManager
from crawler.storage.redis_dedup import RedisDeduplicator
from crawler.storage.exporter import DataExporter

console = Console()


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


def handle_crawl(args):
    setup_logger(args.verbose)

    # 1. Initialize Primary Database Storage (PostgreSQL + pgvector by default)
    if args.sqlite:
        from crawler.storage.sqlite_storage import SQLiteStorage
        console.print(f"[bold yellow]Using SQLite fallback storage:[/bold yellow] {args.sqlite}")
        db_storage = SQLiteStorage(args.sqlite)
        embedder = None
    else:
        from services.storage.pgvector_storage import PgVectorStorage
        console.print(f"[bold cyan]🚀 Connecting directly to PostgreSQL vector database ({args.pg_host}:{args.pg_port}/{args.pg_db})...[/bold cyan]")
        try:
            db_storage = PgVectorStorage(
                host=args.pg_host,
                port=args.pg_port,
                dbname=args.pg_db,
                user=args.pg_user,
                password=args.pg_password,
            )
            console.print(f"[bold green]✓ Connected to PostgreSQL. Current stored jobs: {db_storage.count()}[/bold green]")
        except Exception as e:
            console.print(f"[bold red]❌ Failed to connect to PostgreSQL: {e}[/bold red]")
            console.print("[yellow]Hint: Ensure your PostgreSQL container is running (e.g. 'podman start crawljd-pgvector')[/yellow]")
            sys.exit(1)

        # 2. Initialize Embedder if embedding on-the-fly
        embedder = None
        if not args.no_embed:
            from services.embedder import JobEmbedder
            console.print("[bold cyan]Loading SentenceTransformer embedding model for on-the-fly vectorization...[/bold cyan]")
            embedder = JobEmbedder()
            console.print(f"[bold green]✓ Embedder ready. Vector dimension:[/bold green] {embedder.dim}")

    state_manager = StateManager()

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
        "itviec": ITviecCrawler,
        "careerlink": CareerLinkCrawler,
        "timviec365": TimViec365Crawler,
        "indeed": IndeedCrawler,
        "topcv": TopCVCrawler,
        "topdev": TopDevCrawler,
        "glints": GlintsCrawler,
        "careerviet": CareerVietCrawler,
        "jobsgo": JobsGOCrawler,
        "vieclam24h": Vieclam24hCrawler,
        "123job": OneTwoThreeJobCrawler,
        "ybox": YboxCrawler,
    }

    if args.source == "all":
        targets = list(sources_map.keys())
    else:
        if args.source not in sources_map:
            console.print(f"[bold red]Unknown source:[/bold red] {args.source}")
            return
        targets = [args.source]

    console.print(f"[bold green]Target platforms:[/bold green] {', '.join(targets)}")
    if args.role:
        console.print(f"[bold cyan]Role taxonomy filter:[/bold cyan] {args.role}")

    total_new = 0

    def sigint_handler(sig, frame):
        console.print("\n[bold yellow]⚠️ Crawl interrupted by user! Gracefully shutting down...[/bold yellow]")
        state_manager.save()
        show_stats(db_storage, redis_dedup)
        sys.exit(0)

    signal.signal(signal.SIGINT, sigint_handler)

    for src_name in targets:
        crawler_cls = sources_map[src_name]
        crawler = crawler_cls(
            delay_min=args.delay_min,
            delay_max=args.delay_max,
            redis_dedup=redis_dedup,
        )

        default_start = 0 if src_name == "vietnamworks" else 1
        start_page = state_manager.get_resume_page(src_name, default=default_start) if args.resume else default_start
        existing_ids = db_storage.get_existing_ids(source=src_name) if args.skip_existing else set()

        console.print(f"\n[bold blue]=== Crawling {src_name.upper()} (Start: Page {start_page}, In DB: {len(existing_ids)}) ===[/bold blue]")

        count = 0
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("Jobs: [bold green]{task.completed}[/bold green]"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"[cyan]Streaming from {src_name}...", total=args.limit)

            def make_page_callback(sname):
                def on_page(page_num):
                    state_manager.save_checkpoint(sname, page_num, crawled_count=0, status="running")
                return on_page

            crawl_kwargs = {
                "limit": args.limit,
                "max_pages": args.max_pages,
                "start_page": start_page,
                "existing_ids": existing_ids,
                "on_page_start": make_page_callback(src_name),
                "max_age_days": args.max_age_days,
            }
            if src_name in ["indeed", "itviec", "topcv"] and args.role:
                crawl_kwargs["domain"] = args.role

            try:
                for job in crawler.crawl(**crawl_kwargs):
                    # Dedicated inline text logging per crawler
                    crawler.log_success(job, elapsed_ms=getattr(crawler, "last_latency_ms", 0.0))
                    # Save directly to PostgreSQL (with on-the-fly embedding)
                    should_embed = (embedder is not None)
                    db_storage.save_job(job, embed=should_embed, embedder=embedder)
                    count += 1
                    total_new += 1
                    progress.advance(task, 1)

                    if args.limit and count >= args.limit:
                        break
            except Exception as e:
                console.print(f"[bold red]❌ Error during {src_name} crawl: {e}[/bold red]")
                logging.exception(e)
                state_manager.save_checkpoint(src_name, getattr(crawler, "current_page", start_page), crawled_count=count, status="failed")
                continue

        state_manager.mark_completed(src_name)
        console.print(f"[green]✓ Completed {src_name}:[/green] {count} new active jobs processed directly into database.")

    state_manager.save()
    console.print(f"\n[bold green]🎉 Crawl finished! Total new jobs processed into database: {total_new}[/bold green]\n")
    show_stats(db_storage, redis_dedup)

    # Rebuild VN Market GNN Graph after each crawl batch so /api/v1/market-graph reflects new jobs
    if not args.skip_graph_rebuild and (total_new > 0 or args.force_graph_rebuild):
        rebuild_market_graph_from_args(args)
    elif args.skip_graph_rebuild:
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
    jobs = db_storage.get_all_jobs()
    if args.format == "csv":
        import csv
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            if jobs:
                writer = csv.DictWriter(f, fieldnames=list(jobs[0].keys()))
                writer.writeheader()
                writer.writerows(jobs)
        console.print(f"[bold green]Exported {len(jobs)} jobs to CSV:[/bold green] {args.output}")
    elif args.format == "jsonl":
        import json
        with open(args.output, "w", encoding="utf-8") as f:
            for j in jobs:
                j.pop("embedding", None)  # Omit large raw float arrays from readable jsonl
                f.write(json.dumps(j, ensure_ascii=False, default=str) + "\n")
        console.print(f"[bold green]Exported {len(jobs)} jobs to JSONL:[/bold green] {args.output}")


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
            "itviec",
            "careerlink",
            "timviec365",
            "indeed",
            "topcv",
            "topdev",
            "glints",
            "careerviet",
            "jobsgo",
            "vieclam24h",
            "123job",
            "ybox",
        ],
        help="Platform to crawl",
    )
    crawl_parser.add_argument("--role", type=str, default=None, help="Filter by role category (e.g. software, ai, data, devops_cloud, project)")
    crawl_parser.add_argument("--limit", type=int, default=50, help="Max jobs to crawl per platform")
    crawl_parser.add_argument("--max-pages", type=int, default=None, help="Max pages per platform")
    crawl_parser.add_argument("--max-age-days", type=int, default=30, help="Drop jobs older than this number of days (default: 30)")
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
    metrics_parser = subparsers.add_parser("metrics", help="Show crawling strategy performance leaderboard across all 13 platforms")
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

    args = parser.parse_args()
    if args.command == "crawl":
        handle_crawl(args)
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
