import json
import logging
from pathlib import Path
from typing import Optional, Dict, List, Literal

logger = logging.getLogger(__name__)

CategoryType = Literal["software", "ai", "data", "devops_cloud", "project"]


class RoleClassifier:
    """
    Classifies job postings into one of the 5 canonical domains:
    - software
    - ai
    - data
    - devops_cloud
    - project
    using the curated roles taxonomy from roles.json.
    """

    def __init__(self, roles_path: Optional[Path] = None):
        if roles_path is None:
            # Default to roles.json in repository mappings, config, or module dir
            repo_root = Path(__file__).resolve().parent.parent.parent
            p1 = repo_root / "data" / "mappings" / "roles.json"
            p2 = repo_root / "roles.json"
            p3 = Path(__file__).resolve().parent.parent / "roles.json"
            p4 = repo_root / "config" / "roles.json"
            for p in [p1, p2, p3, p4]:
                if p.exists():
                    roles_path = p
                    break
            if roles_path is None:
                roles_path = p1

        self.roles_path = roles_path
        self.taxonomy: Dict[str, List[str]] = self._load_taxonomy()

    def _load_taxonomy(self) -> Dict[str, List[str]]:
        if not self.roles_path.exists():
            logger.warning(f"roles.json not found at {self.roles_path}")
            return {}

        try:
            with open(self.roles_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading roles taxonomy: {e}")
            return {}

    def classify(self, title: str, skills: Optional[List[str]] = None) -> Optional[CategoryType]:
        """
        Classifies a job based on its title and skills into a canonical domain.
        Priority order: ai > data > devops_cloud > project > software
        """
        if not title:
            return None

        t_lower = title.lower()
        skills_lower = [s.lower() for s in (skills or [])]

        # Prioritized check
        order: List[CategoryType] = ["ai", "data", "devops_cloud", "project", "software"]

        for cat in order:
            keywords = self.taxonomy.get(cat, [])
            for kw in keywords:
                kw_low = kw.lower()
                # Check title
                if kw_low in t_lower:
                    return cat
                # Check skills for exact match
                if any(kw_low == sk or sk in kw_low for sk in skills_lower):
                    return cat

        return None
