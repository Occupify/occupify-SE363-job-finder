"""Safe persistent disk storage for validated user CV uploads.

Writes files atomically using UUID-based filenames under a sanitized per-user
directory inside a mounted volume (default: CV_STORAGE_DIR or <repo_root>/data/cvs),
with strict Path.resolve() containment checks against path traversal.
"""

import hashlib
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Union

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_CV_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB

_SAFE_BUCKET_RE = re.compile(r"[^a-zA-Z0-9_-]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

DEFAULT_CV_MAX_PER_USER = 20
DEFAULT_CV_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


class CVQuotaExceededError(RuntimeError):
    """Raised when CV storage exceeds configured per-user or total byte quotas."""


class CVFileStorage:
    """Mounted filesystem storage for validated CV files."""

    def __init__(
        self,
        base_dir: Optional[Union[str, Path]] = None,
        max_per_user: Optional[int] = None,
        max_total_bytes: Optional[int] = None,
    ):
        if base_dir is not None:
            raw_dir = Path(base_dir)
        else:
            env_dir = os.getenv("CV_STORAGE_DIR", "").strip()
            if env_dir:
                raw_dir = Path(env_dir)
            else:
                raw_dir = Path(__file__).resolve().parents[2] / "data" / "cvs"

        self.base_dir: Path = raw_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_per_user: int = (
            int(max_per_user)
            if max_per_user is not None
            else int(os.getenv("CV_MAX_PER_USER", str(DEFAULT_CV_MAX_PER_USER)))
        )
        self.max_total_bytes: int = (
            int(max_total_bytes)
            if max_total_bytes is not None
            else int(os.getenv("CV_MAX_TOTAL_BYTES", str(DEFAULT_CV_MAX_TOTAL_BYTES)))
        )

    @staticmethod
    def compute_sha256(raw_bytes: bytes) -> str:
        """Compute lowercase hex SHA-256 digest for raw CV bytes."""
        return hashlib.sha256(raw_bytes).hexdigest()

    @staticmethod
    def _sanitize_bucket(user_id: Optional[str]) -> str:
        if not user_id or not isinstance(user_id, str):
            return "guest"
        cleaned = _CTRL_CHARS_RE.sub("", user_id).strip()
        if not cleaned:
            return "guest"
        safe = _SAFE_BUCKET_RE.sub("_", cleaned)[:64]
        return safe if safe.strip("_") else "guest"

    @staticmethod
    def _sanitize_original_filename(original_filename: Optional[str]) -> str:
        if not original_filename or not isinstance(original_filename, str):
            return ""
        cleaned = _CTRL_CHARS_RE.sub("", original_filename).replace("\\", "/").strip()
        name = Path(cleaned).name.strip()
        if len(name) > 255:
            ext = Path(name).suffix
            stem = Path(name).stem[: max(1, 255 - len(ext))]
            name = f"{stem}{ext}"
        return name

    def _resolve_safe_path(self, stored_path: str) -> Path:
        if not stored_path or not isinstance(stored_path, str):
            raise ValueError("stored_path must be a non-empty string")
        if "\x00" in stored_path:
            raise ValueError("Invalid stored_path containing null byte")

        normalized = stored_path.strip().replace("\\", "/")
        if not normalized:
            raise ValueError("stored_path must be a non-empty string")

        rel = Path(normalized)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Path traversal detected in stored_path: {stored_path!r}")

        resolved = (self.base_dir / rel).resolve()
        if not resolved.is_relative_to(self.base_dir) or resolved == self.base_dir:
            raise ValueError(f"Resolved path escapes CV storage directory: {stored_path!r}")
        return resolved

    def exists(self, stored_path: str) -> bool:
        """Return True iff stored_path safely resolves to an existing file under base_dir."""
        try:
            return self._resolve_safe_path(stored_path).is_file()
        except ValueError:
            return False

    def get_total_bytes(self) -> int:
        """Safely sum file sizes under base_dir, ignoring symlinks and vanished files."""
        total = 0
        for root, _, files in os.walk(self.base_dir):
            for fname in files:
                fpath = Path(root) / fname
                try:
                    if not fpath.is_symlink():
                        total += fpath.stat().st_size
                except OSError:
                    continue
        return total

    def save_cv(
        self,
        raw_bytes: bytes,
        user_id: str,
        original_filename: str,
        content_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist validated CV bytes atomically and return storage metadata."""
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            raise ValueError("CV file content must be non-empty bytes")
        if len(raw_bytes) > MAX_CV_SIZE_BYTES:
            raise ValueError(f"CV file exceeds maximum size of {MAX_CV_SIZE_BYTES} bytes")

        safe_filename = self._sanitize_original_filename(original_filename)
        ext = Path(safe_filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported CV file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        if self.max_total_bytes > 0 and (self.get_total_bytes() + len(raw_bytes)) > self.max_total_bytes:
            raise CVQuotaExceededError(
                f"CV storage total quota exceeded ({self.max_total_bytes} bytes limit)"
            )

        clean_user_id = (
            _CTRL_CHARS_RE.sub("", user_id).strip()[:128]
            if isinstance(user_id, str)
            else ""
        ) or "guest"
        bucket = self._sanitize_bucket(clean_user_id)
        bucket_dir = (self.base_dir / bucket).resolve()
        if not bucket_dir.is_relative_to(self.base_dir):
            raise ValueError("Resolved user storage bucket escapes base_dir")
        bucket_dir.mkdir(parents=True, exist_ok=True)

        cv_id = uuid.uuid4().hex
        target_path = (bucket_dir / f"{cv_id}{ext}").resolve()
        if not target_path.is_relative_to(self.base_dir):
            raise ValueError("Resolved target CV path escapes base_dir")

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=bucket_dir,
                prefix=f".{cv_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(raw_bytes)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target_path)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError as exc:
                    logger.warning("Failed to clean up temporary CV file %s: %s", tmp_path, exc)

        sha256_hex = self.compute_sha256(raw_bytes)
        clean_content_type = (
            _CTRL_CHARS_RE.sub("", content_type).strip()[:128]
            if isinstance(content_type, str)
            else ""
        )

        return {
            "cv_id": cv_id,
            "user_id": clean_user_id,
            "original_filename": safe_filename,
            "stored_path": target_path.relative_to(self.base_dir).as_posix(),
            "content_type": clean_content_type,
            "file_size": len(raw_bytes),
            "sha256": sha256_hex,
        }

    def read_cv(self, stored_path: str) -> bytes:
        """Read a stored CV by relative path after strict containment validation."""
        resolved = self._resolve_safe_path(stored_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Stored CV not found: {stored_path}")
        return resolved.read_bytes()

    def delete_cv(self, stored_path: str) -> bool:
        """Safely delete a stored CV file inside base_dir. Returns True if deleted."""
        resolved = self._resolve_safe_path(stored_path)
        if not resolved.is_file():
            return False
        resolved.unlink()
        return True
