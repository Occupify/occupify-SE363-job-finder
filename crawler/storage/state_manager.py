import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

from crawler.config import DATA_DIR

DEFAULT_STATE_FILE = DATA_DIR / "crawler_state.json"


class StateManager:
    def __init__(self, state_file: Path | str = DEFAULT_STATE_FILE):
        self.state_file = Path(state_file)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if not self.state_file.exists():
            return {}
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save(self) -> None:
        """Persist current state to disk."""
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def save_checkpoint(
        self,
        source: str,
        page: int,
        crawled_count: int,
        status: str = "running",
    ) -> None:
        """Update and immediately persist a checkpoint for a source."""
        source_data = self.state.get(source, {})
        source_data.update({
            "last_page": page,
            "total_crawled": source_data.get("total_crawled", 0) + crawled_count,
            "last_batch_count": crawled_count,
            "status": status,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        })
        self.state[source] = source_data
        self.save()

    def mark_interrupted(self, source: str, page: int) -> None:
        """Mark a source as interrupted at a specific page."""
        source_data = self.state.get(source, {})
        source_data.update({
            "last_page": page,
            "status": "interrupted",
            "last_updated": datetime.now(timezone.utc).isoformat(),
        })
        self.state[source] = source_data
        self.save()

    def mark_completed(self, source: str) -> None:
        """Mark a source crawl as fully completed."""
        source_data = self.state.get(source, {})
        source_data.update({
            "status": "completed",
            "last_updated": datetime.now(timezone.utc).isoformat(),
        })
        self.state[source] = source_data
        self.save()

    def get_resume_page(self, source: str, default: int = 1) -> int:
        """Retrieve the page to resume crawling from."""
        source_data = self.state.get(source)
        if not source_data:
            return default
        last_page = source_data.get("last_page", default)
        # If previous run was completed, start fresh from default
        if source_data.get("status") == "completed":
            return default
        return max(last_page, default)

    def get_source_state(self, source: str) -> Dict[str, Any]:
        """Get the stored state for a specific source."""
        return self.state.get(source, {})

    def reset(self, source: Optional[str] = None) -> None:
        """Reset state for a specific source or all sources."""
        if source:
            self.state.pop(source, None)
        else:
            self.state.clear()
        self.save()
