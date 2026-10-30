import json
from pathlib import Path
from typing import List, Optional
from crawler.models.job import JobPosting


class JSONLStorage:
    def __init__(self, file_path: Path | str):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, job: JobPosting) -> None:
        """Append a single JobPosting as a JSON line."""
        with open(self.file_path, "a", encoding="utf-8") as f:
            f.write(job.model_dump_json() + "\n")

    def append_batch(self, jobs: List[JobPosting]) -> None:
        """Append multiple JobPostings in batch."""
        if not jobs:
            return
        with open(self.file_path, "a", encoding="utf-8") as f:
            for job in jobs:
                f.write(job.model_dump_json() + "\n")

    def load_all(self) -> List[JobPosting]:
        """Read all JobPostings from the JSONL file."""
        if not self.file_path.exists():
            return []
        postings = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    postings.append(JobPosting.model_validate_json(line))
        return postings

    def get_existing_ids(self) -> set[str]:
        """Get set of unique job IDs already stored."""
        if not self.file_path.exists():
            return set()
        ids = set()
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "id" in data:
                        ids.add(data["id"])
                except Exception:
                    continue
        return ids
