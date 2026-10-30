#!/usr/bin/env python3
"""CLI utility to embed search text, query PostgreSQL (pgvector) with cosine KNN, and return top job matches."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table

from services.search import JobSearcher

console = Console()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Search suitable job IDs using cosine KNN over pgvector")
    parser.add_argument("query", type=str, help="Search query (e.g. 'Senior Python FastAPI developer')")
    parser.add_argument("--top-k", type=int, default=10, help="Number of jobs to return (default: 10)")
    parser.add_argument("--level", type=str, default=None, help="Filter by job level (e.g. Senior, Junior, Intern)")
    parser.add_argument("--location", type=str, default=None, help="Filter by location (e.g. 'Hồ Chí Minh', 'Hà Nội', 'Remote')")
    args = parser.parse_args()

    searcher = JobSearcher()
    details = searcher.search_with_details(
        args.query,
        top_k=args.top_k,
        level=args.level,
        locations=args.location,
    )
    job_ids = [m["id"] for m in details]

    title_str = f"🔍 Top {len(job_ids)} Suitable Jobs for: '{args.query}'"
    filters = []
    if args.level:
        filters.append(f"Level: {args.level}")
    if args.location:
        filters.append(f"Location: {args.location}")
    if filters:
        title_str += f" [Filters: {', '.join(filters)}]"

    # Display Rich Table
    table = Table(title=title_str, header_style="bold cyan")
    table.add_column("#", justify="center", style="dim", width=4)
    table.add_column("Job ID", style="magenta", width=22)
    table.add_column("Similarity", justify="right", style="green", width=12)
    table.add_column("Title", style="white")
    table.add_column("Company", style="yellow")
    table.add_column("Level", style="cyan")
    table.add_column("Location", style="blue")

    for i, m in enumerate(details, 1):
        similarity_pct = f"{float(m.get('similarity', 0.0)) * 100:.2f}%"
        table.add_row(
            str(i),
            str(m["id"]),
            similarity_pct,
            str(m.get("title", "")),
            str(m.get("company_name", "")),
            str(m.get("job_level") or "-"),
            str(m.get("locations", ""))[:30] if m.get("locations") else "-",
        )

    console.print(table)
    console.print("\n[bold green]Returned Job IDs:[/bold green]")
    print(job_ids)


if __name__ == "__main__":
    main()
