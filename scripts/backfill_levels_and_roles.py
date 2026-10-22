#!/usr/bin/env python3
"""
Backfill script to normalize job_level and role_category for all existing jobs in PostgreSQL.
- Levels: Entry, Fresher, Junior, Middle, Senior
- Roles: ai, data, devops_cloud, project, software
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table
from services.storage.pgvector_storage import PgVectorStorage
from crawler.models.level_matcher import LevelNormalizer
from crawler.models.role_matcher import RoleClassifier

console = Console()


def backfill():
    console.print("[bold blue]Starting database backfill for job_level and role_category...[/bold blue]")
    storage = PgVectorStorage()
    classifier = RoleClassifier()

    with storage._get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, title, skills, job_level, experience, requirements_text, role_category
                FROM jobs;
            """)
            rows = cur.fetchall()
            console.print(f"Found {len(rows)} jobs in database.")

            updates = []
            level_stats = {}
            role_stats = {}

            for r in rows:
                jid, title, skills, raw_level, exp, reqs, existing_role = r

                # 1. Normalize level into Entry, Fresher, Junior, Middle, Senior
                clean_level = LevelNormalizer.normalize(
                    title=title or "",
                    raw_level=raw_level,
                    experience=exp,
                    requirements=reqs,
                )

                # 2. Re-classify role category with token / word matching
                skills_list = [s.strip() for s in (skills or "").split(",") if s.strip()]
                clean_role = classifier.classify(title or "", skills_list) or "unclassified"

                updates.append((clean_level, clean_role, jid))
                level_stats[clean_level] = level_stats.get(clean_level, 0) + 1
                role_stats[clean_role] = role_stats.get(clean_role, 0) + 1

            # Batch update in transactions
            cur.executemany("""
                UPDATE jobs
                SET job_level = %s,
                    role_category = %s
                WHERE id = %s;
            """, updates)

    console.print(f"[bold green]✓ Successfully updated {len(updates)} jobs![/bold green]\n")

    # Display Tables
    ltable = Table(title="🎓 Backfilled Postings by Canonical Level", header_style="bold green")
    ltable.add_column("Level", style="cyan")
    ltable.add_column("Total Postings", justify="right", style="green")
    for lvl, cnt in sorted(level_stats.items(), key=lambda x: -x[1]):
        ltable.add_row(lvl, str(cnt))
    console.print(ltable)

    rtable = Table(title="🎯 Backfilled Postings by Role Domain", header_style="bold yellow")
    rtable.add_column("Role Domain", style="cyan")
    rtable.add_column("Total Postings", justify="right", style="green")
    for r_name, r_cnt in sorted(role_stats.items(), key=lambda x: -x[1]):
        rtable.add_row(r_name, str(r_cnt))
    console.print(rtable)


if __name__ == "__main__":
    backfill()
