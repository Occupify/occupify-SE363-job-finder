import re
from pathlib import Path
from typing import Dict, Any, List
from rich.console import Console
from rich.table import Table

console = Console()
LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "crawlers"


class CrawlerMetricsCollector:
    """
    Parses dedicated per-crawler log files and computes performance metrics:
    - Success Rate %
    - Average Scrape Latency (ms)
    - Total Jobs Scraped
    - Error & WAF Block Counts (403/429)
    - Crawling Strategy Effectiveness Grade
    """

    def __init__(self, logs_dir: Path = LOGS_DIR):
        self.logs_dir = logs_dir

    def collect(self) -> Dict[str, Dict[str, Any]]:
        """Scans all *.log files in logs/crawlers/ and aggregates metrics."""
        results = {}
        if not self.logs_dir.exists():
            return results

        log_files = sorted(self.logs_dir.glob("*.log"))
        for f in log_files:
            crawler_name = f.stem
            stats = self._parse_log_file(f)
            results[crawler_name] = stats

        return results

    def _parse_log_file(self, filepath: Path) -> Dict[str, Any]:
        success_count = 0
        error_count = 0
        block_count = 0  # 403 or 429
        latencies: List[float] = []
        jobs_scraped = 0

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if "[SUCCESS]" in line:
                        success_count += 1
                        jobs_scraped += 1
                        m_time = re.search(r"time=([\d\.]+)ms", line)
                        if m_time:
                            latencies.append(float(m_time.group(1)))
                    elif "[ERROR]" in line:
                        error_count += 1
                        m_code = re.search(r"code=(\d+)", line)
                        if m_code:
                            code = int(m_code.group(1))
                            if code in [403, 429]:
                                block_count += 1
        except Exception:
            pass

        total_reqs = success_count + error_count
        success_rate = (success_count / total_reqs * 100) if total_reqs > 0 else 0.0
        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0

        # Assign strategy rank
        if total_reqs == 0:
            rank = "No Data"
        elif success_rate >= 95.0 and block_count == 0:
            rank = "🥇 Grade A+ (Optimal)"
        elif success_rate >= 90.0 and block_count <= 1:
            rank = "🥈 Grade A (Great)"
        elif success_rate >= 85.0:
            rank = "🥉 Grade B (Good)"
        elif success_rate >= 75.0:
            rank = "Grade C (Moderate)"
        else:
            rank = "Grade D (Strict/Limited)"

        return {
            "success_count": success_count,
            "error_count": error_count,
            "total_requests": total_reqs,
            "success_rate": round(success_rate, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "block_count": block_count,
            "jobs_scraped": jobs_scraped,
            "rank": rank,
        }

    def print_leaderboard(self) -> None:
        """Displays rich console table ranking platforms by crawling effectiveness."""
        data = self.collect()
        if not data:
            console.print("[yellow]No crawler log files found in logs/crawlers/ yet.[/yellow]")
            return

        table = Table(title="📊 13-Platform Crawling Strategy Leaderboard", header_style="bold cyan")
        table.add_column("Platform", style="cyan", width=14)
        table.add_column("Success Rate", justify="right", style="green")
        table.add_column("Avg Latency", justify="right", style="yellow")
        table.add_column("Jobs Scraped", justify="right", style="magenta")
        table.add_column("Errors", justify="right", style="red")
        table.add_column("429/403 Blocks", justify="right", style="bold red")
        table.add_column("Strategy Verdict", style="white")

        # Sort descending by success rate then jobs scraped
        sorted_platforms = sorted(
            data.items(),
            key=lambda x: (x[1]["success_rate"], x[1]["jobs_scraped"], -x[1]["avg_latency_ms"]),
            reverse=True,
        )

        for name, m in sorted_platforms:
            succ_str = f"{m['success_rate']:.1f}%"
            lat_str = f"{m['avg_latency_ms']:.0f} ms" if m['avg_latency_ms'] > 0 else "-"
            table.add_row(
                name,
                succ_str,
                lat_str,
                str(m["jobs_scraped"]),
                str(m["error_count"]),
                str(m["block_count"]),
                m["rank"],
            )

        console.print(table)
